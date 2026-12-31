from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from stockpulse.config import normalize_tw_symbol
from stockpulse.engine.orderflow import (
    BarOrderflowProxy,
    BigTradeEvent,
    OrderflowTracker,
    is_full_body_confirmation,
)
from stockpulse.engine.volume_profile import (
    VolumeProfile,
    build_volume_profile_from_bars,
    find_impulse_lvns,
)
from stockpulse.market.calendar import EOD_FLATTEN_TIME, TAIPEI_TZ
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


class EngineState(StrEnum):
    BALANCED = "BALANCED"
    IMBALANCE_LONG = "IMBALANCE_LONG"
    IMBALANCE_SHORT = "IMBALANCE_SHORT"
    LVN_ALERT_LONG = "LVN_ALERT_LONG"
    LVN_ALERT_SHORT = "LVN_ALERT_SHORT"
    IN_POSITION_LONG = "IN_POSITION_LONG"
    IN_POSITION_SHORT = "IN_POSITION_SHORT"
    SESSION_CLOSED = "SESSION_CLOSED"


class SignalEventType(StrEnum):
    OUT_OF_BALANCE = "OUT_OF_BALANCE"
    LVN_ALERT = "LVN_ALERT"
    ENTRY_TRIGGER = "ENTRY_TRIGGER"
    MOVE_TO_BE = "MOVE_TO_BE"
    TAKE_PROFIT_POC = "TAKE_PROFIT_POC"
    TRAILING_STOP = "TRAILING_STOP"
    STOP_LOSS = "STOP_LOSS"
    EOD_FLATTEN = "EOD_FLATTEN"
    STOP_BREACHED_T0_LOCKED = "STOP_BREACHED_T0_LOCKED"
    BALANCE_RETURN_EXIT = "BALANCE_RETURN_EXIT"
    PORTFOLIO_DRAWDOWN_HALT = "PORTFOLIO_DRAWDOWN_HALT"


class SignalEvent(BaseModel):
    """Immutable domain event emitted by ``SymbolAuctionEngine``."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    symbol: str
    event_type: SignalEventType
    side: TradeSide | None
    price: Decimal
    orderflow_mode: OrderflowMode
    stop_price: Decimal | None = None
    target_poc: Decimal | None = None
    retest_extreme: Decimal | None = None
    lvn_price: Decimal | None = None
    is_trend_extension: bool = False
    cvd: int = 0
    reason: str = ""


class ActivePositionPlan(BaseModel):
    """Mutable state tracking an approved, open intraday position."""

    side: TradeSide
    entry_price: Decimal
    stop_price: Decimal
    initial_stop_price: Decimal
    retest_extreme: Decimal
    moved_to_be: bool = False
    target_poc: Decimal | None = None
    is_trend_extension: bool = False
    trailing_stop_price: Decimal | None = None
    cost_adjusted_be: Decimal | None = None


def _to_taipei(ts: datetime) -> datetime:
    return ts.replace(tzinfo=TAIPEI_TZ) if ts.tzinfo is None else ts.astimezone(TAIPEI_TZ)


def _safe_step_down(price: Decimal, ticks: int) -> Decimal:
    try:
        return step_ticks(price, -ticks)
    except ValueError:
        return Decimal("0.01")


class SymbolAuctionEngine:
    """Deterministic Direction -> Location -> Trigger Auction Market Theory state machine."""

    def __init__(
        self,
        symbol: str,
        prior_profile: VolumeProfile,
        prior_pocs: Sequence[Decimal] | None = None,
        *,
        allow_short: bool = True,
        can_day_trade: bool = True,
        orderflow_mode: OrderflowMode = OrderflowMode.TICK_AGGRESSOR,
        lvn_proximity_ticks: int = 2,
    ) -> None:
        self.symbol = normalize_tw_symbol(symbol)
        self.prior_profile = prior_profile
        raw_pocs = [prior_profile.poc] if prior_pocs is None else list(prior_pocs)
        self.prior_pocs: list[Decimal] = sorted(
            {round_to_tick(p, "nearest") for p in raw_pocs}
        )
        self.allow_short = allow_short
        self.can_day_trade = can_day_trade
        self.orderflow_mode = orderflow_mode
        self.lvn_proximity_ticks = max(0, lvn_proximity_ticks)

        self.state: EngineState = EngineState.BALANCED
        self.position: ActivePositionPlan | None = None
        self.active_lvns: list[Decimal] = []
        self.active_lvn: Decimal | None = None
        self.impulse_origin: Decimal | None = None
        self.impulse_extreme: Decimal | None = None
        self.session_high: Decimal | None = None
        self.session_low: Decimal | None = None

        self._tick_tracker = OrderflowTracker(self.symbol)
        self._bar_proxy_1m = BarOrderflowProxy(self.symbol)
        self._bar_proxy_5m = BarOrderflowProxy(self.symbol)

        self._seen_1m_bars: list[CandleBar] = []
        self._seen_5m_bars: list[CandleBar] = []
        self._touched_pocs: set[Decimal] = set()
        self._impulse_start_ts: datetime | None = None

        # Retest tracking state
        self._retest_delta_acc: int = 0
        self._retest_counter_flow_seen: bool = False
        self._retest_extreme: Decimal | None = None
        self._retest_big_trade: BigTradeEvent | None = None

        # Structural trailing stop state for Trend Extension Day
        self._trail_best_extreme: Decimal | None = None
        self._trail_pullback_extreme: Decimal | None = None

    @property
    def current_cvd(self) -> int:
        if self.orderflow_mode == OrderflowMode.TICK_AGGRESSOR:
            return self._tick_tracker.cvd
        if self._bar_proxy_1m.observed_count > 0:
            return self._bar_proxy_1m.cvd
        return self._bar_proxy_5m.cvd

    def confirm_position_opened(self, plan: ActivePositionPlan) -> None:
        """Transition into active position state once RiskEngine approves and opens the trade."""
        self.position = plan
        self.state = (
            EngineState.IN_POSITION_LONG
            if plan.side == TradeSide.LONG
            else EngineState.IN_POSITION_SHORT
        )
        self._trail_best_extreme = plan.entry_price
        self._trail_pullback_extreme = None

    def mark_position_closed(self) -> None:
        """Clear active position state and return to ``BALANCED`` unless session is closed."""
        self.position = None
        self._trail_best_extreme = None
        self._trail_pullback_extreme = None
        self._reset_retest_state()
        if self.state != EngineState.SESSION_CLOSED:
            self.state = EngineState.BALANCED

    def update_stop_price(self, new_stop: Decimal, *, moved_to_be: bool = False) -> None:
        """Update the active position's stop price (e.g., Cost-Adjusted Break-Even)."""
        if self.position is None:
            return
        self.position.stop_price = new_stop
        if moved_to_be:
            self.position.moved_to_be = True

    def check_eod_flatten(self, ts: datetime, current_price: Decimal) -> SignalEvent | None:
        """Enforce mandatory ``13:15 Asia/Taipei`` flatten with zero overnight positions."""
        if self.state == EngineState.SESSION_CLOSED:
            return None
        local_ts = _to_taipei(ts)
        if local_ts.time() < EOD_FLATTEN_TIME:
            return None

        event: SignalEvent | None = None
        if self.position is not None:
            event = SignalEvent(
                timestamp=ts,
                symbol=self.symbol,
                event_type=SignalEventType.EOD_FLATTEN,
                side=self.position.side,
                price=current_price,
                orderflow_mode=self.orderflow_mode,
                stop_price=self.position.stop_price,
                target_poc=self.position.target_poc,
                is_trend_extension=self.position.is_trend_extension,
                cvd=self.current_cvd,
                reason="eod_flatten_window",
            )
            self.position = None

        self.state = EngineState.SESSION_CLOSED
        self._reset_retest_state()
        return event

    def _reset_retest_state(self) -> None:
        self.active_lvn = None
        self._retest_delta_acc = 0
        self._retest_counter_flow_seen = False
        self._retest_extreme = None
        self._retest_big_trade = None

    def _reset_to_balanced(self) -> None:
        self.state = EngineState.BALANCED
        self.active_lvns = []
        self.impulse_origin = None
        self.impulse_extreme = None
        self._impulse_start_ts = None
        self._reset_retest_state()

    def _update_session_range(self, low: Decimal, high: Decimal) -> None:
        self.session_low = low if self.session_low is None else min(self.session_low, low)
        self.session_high = high if self.session_high is None else max(self.session_high, high)
        for poc in self.prior_pocs:
            if low <= poc <= high:
                self._touched_pocs.add(poc)

    def _find_ahead_poc(self, side: TradeSide, price: Decimal) -> Decimal | None:
        if side == TradeSide.LONG:
            candidates = [p for p in self.prior_pocs if p > price and p not in self._touched_pocs]
            return min(candidates) if candidates else None
        candidates = [p for p in self.prior_pocs if p < price and p not in self._touched_pocs]
        return max(candidates) if candidates else None

    def _is_trend_extension(self, side: TradeSide, price: Decimal) -> tuple[bool, Decimal | None]:
        ahead_poc = self._find_ahead_poc(side, price)
        range_exceeded = False
        if self.session_high is not None and self.session_low is not None:
            session_range = self.session_high - self.session_low
            range_exceeded = (
                session_range > _TREND_EXTENSION_RANGE_MULTIPLIER * self.prior_profile.va_width
            )
        if ahead_poc is None or range_exceeded:
            return True, None
        return False, ahead_poc

    def _find_nearby_lvn(self, low: Decimal, high: Decimal) -> Decimal | None:
        for lvn in self.active_lvns:
            lower = _safe_step_down(lvn, self.lvn_proximity_ticks)
            upper = step_ticks(lvn, self.lvn_proximity_ticks)
            if low <= upper and high >= lower:
                return lvn
        return None

    def _recompute_impulse_lvns(self) -> None:
        if self.impulse_origin is None or self.impulse_extreme is None:
            return
        start_ts = self._impulse_start_ts
        source_bars = (
            [b for b in self._seen_1m_bars if start_ts is None or b.timestamp >= start_ts]
            if self._seen_1m_bars
            else [b for b in self._seen_5m_bars if start_ts is None or b.timestamp >= start_ts]
        )
        impulse_vp = build_volume_profile_from_bars(source_bars)
        if impulse_vp is None:
            self.active_lvns = []
            return
        self.active_lvns = find_impulse_lvns(impulse_vp, self.impulse_origin, self.impulse_extreme)

    def _check_position_price(
        self, ts: datetime, open_price: Decimal, low: Decimal, high: Decimal
    ) -> list[SignalEvent]:
        pos = self.position
        if pos is None:
            return []

        is_trail = (
            pos.is_trend_extension
            and pos.trailing_stop_price is not None
            and pos.stop_price == pos.trailing_stop_price
        )
        stop_event_type = (
            SignalEventType.TRAILING_STOP if is_trail else SignalEventType.STOP_LOSS
        )
        stop_reason = "trailing_stop_hit" if is_trail else "stop_loss_hit"

        events: list[SignalEvent] = []
        if pos.side == TradeSide.LONG:
            # 1) Gap open at or below stop fills at actual open/trade price.
            if open_price <= pos.stop_price:
                events.append(
                    SignalEvent(
                        timestamp=ts,
                        symbol=self.symbol,
                        event_type=stop_event_type,
                        side=pos.side,
                        price=open_price,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=pos.stop_price,
                        target_poc=pos.target_poc,
                        is_trend_extension=pos.is_trend_extension,
                        cvd=self.current_cvd,
                        reason=stop_reason,
                    )
                )
                self.mark_position_closed()
                return events

            # 2) Gap open at or above target POC fills before any later intrabar pullback.
            if (
                not pos.is_trend_extension
                and pos.target_poc is not None
                and open_price >= pos.target_poc
            ):
                events.append(
                    SignalEvent(
                        timestamp=ts,
                        symbol=self.symbol,
                        event_type=SignalEventType.TAKE_PROFIT_POC,
                        side=pos.side,
                        price=open_price,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=pos.stop_price,
                        target_poc=pos.target_poc,
                        is_trend_extension=False,
                        cvd=self.current_cvd,
                        reason="prior_poc_reached",
                    )
                )
                self.mark_position_closed()
                return events

            # 3) Intrabar stop loss / trailing stop takes priority over intrabar target.
            if low <= pos.stop_price:
                events.append(
                    SignalEvent(
                        timestamp=ts,
                        symbol=self.symbol,
                        event_type=stop_event_type,
                        side=pos.side,
                        price=pos.stop_price,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=pos.stop_price,
                        target_poc=pos.target_poc,
                        is_trend_extension=pos.is_trend_extension,
                        cvd=self.current_cvd,
                        reason=stop_reason,
                    )
                )
                self.mark_position_closed()
                return events

            # 4) Non-extension intrabar POC take-profit.
            if not pos.is_trend_extension and pos.target_poc is not None and high >= pos.target_poc:
                events.append(
                    SignalEvent(
                        timestamp=ts,
                        symbol=self.symbol,
                        event_type=SignalEventType.TAKE_PROFIT_POC,
                        side=pos.side,
                        price=pos.target_poc,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=pos.stop_price,
                        target_poc=pos.target_poc,
                        is_trend_extension=False,
                        cvd=self.current_cvd,
                        reason="prior_poc_reached",
                    )
                )
                self.mark_position_closed()
                return events

            # 5) Move to Cost-Adjusted Break-Even once price clears both retest extreme and BE.
            be_stop = (
                pos.cost_adjusted_be if pos.cost_adjusted_be is not None else pos.entry_price
            )
            if not pos.moved_to_be and high > pos.retest_extreme and high > be_stop:
                pos.moved_to_be = True
                if be_stop > pos.stop_price:
                    pos.stop_price = be_stop
                    events.append(
                        SignalEvent(
                            timestamp=ts,
                            symbol=self.symbol,
                            event_type=SignalEventType.MOVE_TO_BE,
                            side=pos.side,
                            price=high,
                            orderflow_mode=self.orderflow_mode,
                            stop_price=be_stop,
                            target_poc=pos.target_poc,
                            retest_extreme=pos.retest_extreme,
                            is_trend_extension=pos.is_trend_extension,
                            cvd=self.current_cvd,
                            reason="retest_extreme_broken",
                        )
                    )
            return events

        # SHORT position management
        if open_price >= pos.stop_price:
            events.append(
                SignalEvent(
                    timestamp=ts,
                    symbol=self.symbol,
                    event_type=stop_event_type,
                    side=pos.side,
                    price=open_price,
                    orderflow_mode=self.orderflow_mode,
                    stop_price=pos.stop_price,
                    target_poc=pos.target_poc,
                    is_trend_extension=pos.is_trend_extension,
                    cvd=self.current_cvd,
                    reason=stop_reason,
                )
            )
            self.mark_position_closed()
            return events

        if (
            not pos.is_trend_extension
            and pos.target_poc is not None
            and open_price <= pos.target_poc
        ):
            events.append(
                SignalEvent(
                    timestamp=ts,
                    symbol=self.symbol,
                    event_type=SignalEventType.TAKE_PROFIT_POC,
                    side=pos.side,
                    price=open_price,
                    orderflow_mode=self.orderflow_mode,
                    stop_price=pos.stop_price,
                    target_poc=pos.target_poc,
                    is_trend_extension=False,
                    cvd=self.current_cvd,
                    reason="prior_poc_reached",
                )
            )
            self.mark_position_closed()
            return events

        if high >= pos.stop_price:
            events.append(
                SignalEvent(
                    timestamp=ts,
                    symbol=self.symbol,
                    event_type=stop_event_type,
                    side=pos.side,
                    price=pos.stop_price,
                    orderflow_mode=self.orderflow_mode,
                    stop_price=pos.stop_price,
                    target_poc=pos.target_poc,
                    is_trend_extension=pos.is_trend_extension,
                    cvd=self.current_cvd,
                    reason=stop_reason,
                )
            )
            self.mark_position_closed()
            return events

        if not pos.is_trend_extension and pos.target_poc is not None and low <= pos.target_poc:
            events.append(
                SignalEvent(
                    timestamp=ts,
                    symbol=self.symbol,
                    event_type=SignalEventType.TAKE_PROFIT_POC,
                    side=pos.side,
                    price=pos.target_poc,
                    orderflow_mode=self.orderflow_mode,
                    stop_price=pos.stop_price,
                    target_poc=pos.target_poc,
                    is_trend_extension=False,
                    cvd=self.current_cvd,
                    reason="prior_poc_reached",
                )
            )
            self.mark_position_closed()
            return events

        be_stop = pos.cost_adjusted_be if pos.cost_adjusted_be is not None else pos.entry_price
        if not pos.moved_to_be and low < pos.retest_extreme and low < be_stop:
            pos.moved_to_be = True
            if be_stop < pos.stop_price:
                pos.stop_price = be_stop
                events.append(
                    SignalEvent(
                        timestamp=ts,
                        symbol=self.symbol,
                        event_type=SignalEventType.MOVE_TO_BE,
                        side=pos.side,
                        price=low,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=be_stop,
                        target_poc=pos.target_poc,
                        retest_extreme=pos.retest_extreme,
                        is_trend_extension=pos.is_trend_extension,
                        cvd=self.current_cvd,
                        reason="retest_extreme_broken",
                    )
                )
        return events

    def _update_trailing_stop(self, bar: CandleBar) -> None:
        pos = self.position
        if pos is None or not pos.is_trend_extension:
            return

        if pos.side == TradeSide.LONG:
            if self._trail_best_extreme is None:
                self._trail_best_extreme = bar.high
                return
            if bar.high > self._trail_best_extreme:
                if self._trail_pullback_extreme is not None:
                    pullback_tick = round_to_tick(self._trail_pullback_extreme, "nearest")
                    candidate = _safe_step_down(pullback_tick, 1)
                    if candidate > pos.stop_price:
                        pos.stop_price = candidate
                        pos.trailing_stop_price = candidate
                self._trail_best_extreme = bar.high
                self._trail_pullback_extreme = None
            else:
                self._trail_pullback_extreme = (
                    bar.low
                    if self._trail_pullback_extreme is None
                    else min(self._trail_pullback_extreme, bar.low)
                )
            return

        # SHORT trailing stop
        if self._trail_best_extreme is None:
            self._trail_best_extreme = bar.low
            return
        if bar.low < self._trail_best_extreme:
            if self._trail_pullback_extreme is not None:
                candidate = step_ticks(round_to_tick(self._trail_pullback_extreme, "nearest"), 1)
                if candidate < pos.stop_price:
                    pos.stop_price = candidate
                    pos.trailing_stop_price = candidate
            self._trail_best_extreme = bar.low
            self._trail_pullback_extreme = None
        else:
            self._trail_pullback_extreme = (
                bar.high
                if self._trail_pullback_extreme is None
                else max(self._trail_pullback_extreme, bar.high)
            )

    def _emit_lvn_alert(
        self, ts: datetime, side: TradeSide, price: Decimal, lvn: Decimal
    ) -> SignalEvent:
        self.state = (
            EngineState.LVN_ALERT_LONG if side == TradeSide.LONG else EngineState.LVN_ALERT_SHORT
        )
        self._reset_retest_state()
        self.active_lvn = lvn
        is_ext, target_poc = self._is_trend_extension(side, price)
        return SignalEvent(
            timestamp=ts,
            symbol=self.symbol,
            event_type=SignalEventType.LVN_ALERT,
            side=side,
            price=price,
            orderflow_mode=self.orderflow_mode,
            target_poc=target_poc,
            lvn_price=lvn,
            is_trend_extension=is_ext,
            cvd=self.current_cvd,
            reason="impulse_lvn_retest",
        )

    def on_trade(self, trade: TradePrint) -> list[SignalEvent]:
        """Process one live trade print in ``TICK_AGGRESSOR`` mode."""
        if trade.is_trial or trade.serial == SESSION_MARKER_SERIAL:
            return []

        eod = self.check_eod_flatten(trade.timestamp, trade.price)
        if self.state == EngineState.SESSION_CLOSED:
            return [eod] if eod is not None else []

        self._update_session_range(trade.price, trade.price)
        big_trade = (
            self._tick_tracker.ingest_trade(trade)
            if self.orderflow_mode == OrderflowMode.TICK_AGGRESSOR
            else None
        )

        if self.state in (EngineState.IN_POSITION_LONG, EngineState.IN_POSITION_SHORT):
            return self._check_position_price(
                trade.timestamp, trade.price, trade.price, trade.price
            )

        events: list[SignalEvent] = []
        if self.state == EngineState.IMBALANCE_LONG:
            lvn = self._find_nearby_lvn(trade.price, trade.price)
            if lvn is not None:
                events.append(
                    self._emit_lvn_alert(trade.timestamp, TradeSide.LONG, trade.price, lvn)
                )
        elif self.state == EngineState.IMBALANCE_SHORT:
            lvn = self._find_nearby_lvn(trade.price, trade.price)
            if lvn is not None:
                events.append(
                    self._emit_lvn_alert(trade.timestamp, TradeSide.SHORT, trade.price, lvn)
                )

        if self.state == EngineState.LVN_ALERT_LONG:
            self._retest_extreme = (
                trade.price
                if self._retest_extreme is None
                else min(self._retest_extreme, trade.price)
            )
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

        elif self.state == EngineState.LVN_ALERT_SHORT:
            self._retest_extreme = (
                trade.price
                if self._retest_extreme is None
                else max(self._retest_extreme, trade.price)
            )
            agg = self._tick_tracker.last_aggressor
            if (
                big_trade is not None
                and big_trade.aggressor == AggressorSide.SELL
                and self._retest_delta_acc > 0
            ):
                self._retest_big_trade = big_trade
                self._retest_counter_flow_seen = True
            if agg == AggressorSide.BUY:
                self._retest_delta_acc += trade.size
            elif agg == AggressorSide.SELL:
                self._retest_delta_acc -= trade.size

        return events

    def on_1m_bar(self, bar: CandleBar) -> list[SignalEvent]:
        """Process a completed 1-minute bar for trigger confirmation and exit management."""
        eod = self.check_eod_flatten(bar.timestamp, bar.close)
        if self.state == EngineState.SESSION_CLOSED:
            return [eod] if eod is not None else []

        self._update_session_range(bar.low, bar.high)
        self._seen_1m_bars.append(bar)

        bar_big_trade: BigTradeEvent | None = None
        bar_delta = 0
        if self.orderflow_mode == OrderflowMode.BAR_PROXY:
            bar_big_trade = self._bar_proxy_1m.ingest_bar(bar)
            bar_delta = self._bar_proxy_1m.last_delta

        if self.state in (EngineState.IN_POSITION_LONG, EngineState.IN_POSITION_SHORT):
            events = self._check_position_price(bar.timestamp, bar.open, bar.low, bar.high)
            if self.position is not None:
                self._update_trailing_stop(bar)
            return events

        events: list[SignalEvent] = []
        if self.state == EngineState.IMBALANCE_LONG:
            lvn = self._find_nearby_lvn(bar.low, bar.high)
            if lvn is not None:
                events.append(self._emit_lvn_alert(bar.timestamp, TradeSide.LONG, bar.close, lvn))
        elif self.state == EngineState.IMBALANCE_SHORT:
            lvn = self._find_nearby_lvn(bar.low, bar.high)
            if lvn is not None:
                events.append(self._emit_lvn_alert(bar.timestamp, TradeSide.SHORT, bar.close, lvn))

        if self.state == EngineState.LVN_ALERT_LONG and self.active_lvn is not None:
            self._retest_extreme = (
                bar.low if self._retest_extreme is None else min(self._retest_extreme, bar.low)
            )
            if self.orderflow_mode == OrderflowMode.BAR_PROXY:
                if (
                    bar_big_trade is not None
                    and bar_big_trade.aggressor == AggressorSide.BUY
                    and self._retest_delta_acc < 0
                ):
                    self._retest_big_trade = bar_big_trade
                    self._retest_counter_flow_seen = True
                self._retest_delta_acc += bar_delta

            # If bar closed decisively below the LVN, absorption failed; reset retest evidence.
            if bar.close < self.active_lvn:
                self._retest_big_trade = None
                self._retest_counter_flow_seen = False
                self._retest_delta_acc = 0
                self._retest_extreme = None
                return events

            if (
                self._retest_counter_flow_seen
                and self._retest_big_trade is not None
                and self.current_cvd > 0
                and is_full_body_confirmation(bar, TradeSide.LONG, self.active_lvn)
            ):
                stop_anchors = [self._retest_big_trade.price, self.active_lvn]
                if self._retest_extreme is not None:
                    stop_anchors.append(self._retest_extreme)
                stop_price = _safe_step_down(
                    round_to_tick(min(stop_anchors), "down"), 1
                )
                is_ext, target_poc = self._is_trend_extension(TradeSide.LONG, bar.close)
                retest_swing = (
                    max(self.impulse_extreme, bar.high)
                    if self.impulse_extreme is not None
                    else bar.high
                )
                events.append(
                    SignalEvent(
                        timestamp=bar.timestamp,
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
                # Consume big trade so subsequent bars cannot re-fire without fresh confirmation.
                self._retest_big_trade = None
            return events

        if self.state == EngineState.LVN_ALERT_SHORT and self.active_lvn is not None:
            self._retest_extreme = (
                bar.high if self._retest_extreme is None else max(self._retest_extreme, bar.high)
            )
            if self.orderflow_mode == OrderflowMode.BAR_PROXY:
                if (
                    bar_big_trade is not None
                    and bar_big_trade.aggressor == AggressorSide.SELL
                    and self._retest_delta_acc > 0
                ):
                    self._retest_big_trade = bar_big_trade
                    self._retest_counter_flow_seen = True
                self._retest_delta_acc += bar_delta

            if bar.close > self.active_lvn:
                self._retest_big_trade = None
                self._retest_counter_flow_seen = False
                self._retest_delta_acc = 0
                self._retest_extreme = None
                return events

            if (
                self._retest_counter_flow_seen
                and self._retest_big_trade is not None
                and self.current_cvd < 0
                and is_full_body_confirmation(bar, TradeSide.SHORT, self.active_lvn)
            ):
                stop_anchors = [self._retest_big_trade.price, self.active_lvn]
                if self._retest_extreme is not None:
                    stop_anchors.append(self._retest_extreme)
                stop_price = step_ticks(round_to_tick(max(stop_anchors), "up"), 1)
                is_ext, target_poc = self._is_trend_extension(TradeSide.SHORT, bar.close)
                retest_swing = (
                    min(self.impulse_extreme, bar.low)
                    if self.impulse_extreme is not None
                    else bar.low
                )
                events.append(
                    SignalEvent(
                        timestamp=bar.timestamp,
                        symbol=self.symbol,
                        event_type=SignalEventType.ENTRY_TRIGGER,
                        side=TradeSide.SHORT,
                        price=bar.close,
                        orderflow_mode=self.orderflow_mode,
                        stop_price=stop_price,
                        target_poc=target_poc,
                        retest_extreme=retest_swing,
                        lvn_price=self.active_lvn,
                        is_trend_extension=is_ext,
                        cvd=self.current_cvd,
                        reason="absorption_big_trade_full_body_short",
                    )
                )
                self._retest_big_trade = None
            return events

        return events

    def on_5m_bar(self, bar: CandleBar) -> list[SignalEvent]:
        """Process a completed 5-minute bar for Step 1 Direction and Impulse LVN updates."""
        eod = self.check_eod_flatten(bar.timestamp, bar.close)
        if self.state == EngineState.SESSION_CLOSED:
            return [eod] if eod is not None else []

        self._update_session_range(bar.low, bar.high)
        self._seen_5m_bars.append(bar)
        if self.orderflow_mode == OrderflowMode.BAR_PROXY:
            self._bar_proxy_5m.ingest_bar(bar)

        events: list[SignalEvent] = []
        if self.state == EngineState.BALANCED:
            cvd = self.current_cvd
            if bar.close > self.prior_profile.vah and cvd > 0:
                self.state = EngineState.IMBALANCE_LONG
                self._impulse_start_ts = bar.timestamp
                self.impulse_origin = min(bar.low, self.prior_profile.vah)
                self.impulse_extreme = bar.high
                self._recompute_impulse_lvns()
                is_ext, target_poc = self._is_trend_extension(TradeSide.LONG, bar.close)
                events.append(
                    SignalEvent(
                        timestamp=bar.timestamp,
                        symbol=self.symbol,
                        event_type=SignalEventType.OUT_OF_BALANCE,
                        side=TradeSide.LONG,
                        price=bar.close,
                        orderflow_mode=self.orderflow_mode,
                        target_poc=target_poc,
                        is_trend_extension=is_ext,
                        cvd=cvd,
                        reason="5m_close_above_vah_with_positive_cvd",
                    )
                )
            elif (
                bar.close < self.prior_profile.val
                and cvd < 0
                and self.allow_short
                and self.can_day_trade
            ):
                self.state = EngineState.IMBALANCE_SHORT
                self._impulse_start_ts = bar.timestamp
                self.impulse_origin = max(bar.high, self.prior_profile.val)
                self.impulse_extreme = bar.low
                self._recompute_impulse_lvns()
                is_ext, target_poc = self._is_trend_extension(TradeSide.SHORT, bar.close)
                events.append(
                    SignalEvent(
                        timestamp=bar.timestamp,
                        symbol=self.symbol,
                        event_type=SignalEventType.OUT_OF_BALANCE,
                        side=TradeSide.SHORT,
                        price=bar.close,
                        orderflow_mode=self.orderflow_mode,
                        target_poc=target_poc,
                        is_trend_extension=is_ext,
                        cvd=cvd,
                        reason="5m_close_below_val_with_negative_cvd",
                    )
                )
            return events

        if self.state in (EngineState.IMBALANCE_LONG, EngineState.LVN_ALERT_LONG):
            if bar.close < self.prior_profile.val:
                self._reset_to_balanced()
                return events
            self.impulse_extreme = (
                bar.high if self.impulse_extreme is None else max(self.impulse_extreme, bar.high)
            )
            self._recompute_impulse_lvns()
            return events

        if self.state in (EngineState.IMBALANCE_SHORT, EngineState.LVN_ALERT_SHORT):
            if bar.close > self.prior_profile.vah:
                self._reset_to_balanced()
                return events
            self.impulse_extreme = (
                bar.low if self.impulse_extreme is None else min(self.impulse_extreme, bar.low)
            )
            self._recompute_impulse_lvns()
            return events

        return events

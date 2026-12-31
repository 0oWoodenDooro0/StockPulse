from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from stockpulse.config import normalize_tw_symbol
from stockpulse.market.models import TradeSide
from stockpulse.risk.engine import DailySessionRiskState
from stockpulse.risk.swing import OpenSwingPosition, PortfolioRiskState

_TAIPEI_TZ = ZoneInfo("Asia/Taipei")
_ZERO = Decimal("0")


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _require_finite_decimal(name: str, value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal, got {value!r}")
    return value


def _validate_trade_date(trade_date: date) -> date:
    """Reject ``datetime`` instances and non-``date`` values for exact-day filters."""
    if isinstance(trade_date, datetime):
        raise ValueError(f"trade_date must be a date, not datetime, got {trade_date!r}")
    if not isinstance(trade_date, date):
        raise ValueError(f"trade_date must be a date, got {trade_date!r}")
    return trade_date


class JournalTradeRecord(BaseModel):
    """Immutable completed intraday trade entry stored in SQLite."""

    model_config = ConfigDict(frozen=True)

    id: int | None = None
    trade_date: date
    symbol: str
    side: TradeSide
    mode: str = "paper"
    entry_time: datetime
    exit_time: datetime
    entry_price: Decimal
    exit_price: Decimal
    stop_price: Decimal
    shares: int = Field(gt=0)
    gross_pnl: Decimal
    fees_and_tax: Decimal
    net_pnl: Decimal
    r_multiple: Decimal | None = None
    exit_reason: str = ""
    notes: str = ""

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, v: str) -> str:
        return normalize_tw_symbol(v)

    @field_validator(
        "entry_price",
        "exit_price",
        "stop_price",
        "gross_pnl",
        "fees_and_tax",
        "net_pnl",
    )
    @classmethod
    def _valid_decimals(cls, v: Decimal) -> Decimal:
        return _require_finite_decimal("decimal_field", v)

    @field_validator("r_multiple")
    @classmethod
    def _valid_optional_r(cls, v: Decimal | None) -> Decimal | None:
        if v is None:
            return None
        return _require_finite_decimal("r_multiple", v)


class JournalSummary(BaseModel):
    """Exact ``Decimal`` performance summary over a filtered set of journal trades.

    ``win_rate`` is a ratio in ``[0, 1]``. ``profit_factor`` is ``None`` when there are
    no losing trades (avoiding synthetic infinity). ``max_drawdown`` is a non-negative
    TWD peak-to-trough drop of cumulative ``net_pnl``.
    """

    model_config = ConfigDict(frozen=True)

    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: Decimal
    gross_pnl: Decimal
    total_fees_and_tax: Decimal
    net_pnl: Decimal
    profit_factor: Decimal | None
    expectancy: Decimal
    max_drawdown: Decimal
    avg_r_multiple: Decimal | None


class IntradayJournal:
    """SQLite-backed ledger for daily sessions, signal events, and intraday trades."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._in_transaction = 0
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS daily_sessions (
                trade_date TEXT PRIMARY KEY,
                starting_equity TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                open_risk_json TEXT NOT NULL,
                open_notional_json TEXT NOT NULL DEFAULT '{}',
                trades_closed INTEGER NOT NULL,
                halted INTEGER NOT NULL,
                halt_reason TEXT,
                base_risk_pct TEXT NOT NULL,
                daily_max_loss_pct TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS signal_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                event_type TEXT NOT NULL,
                side TEXT,
                price TEXT,
                details_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                mode TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT NOT NULL,
                entry_price TEXT NOT NULL,
                exit_price TEXT NOT NULL,
                stop_price TEXT NOT NULL,
                shares INTEGER NOT NULL,
                gross_pnl TEXT NOT NULL,
                fees_and_tax TEXT NOT NULL,
                net_pnl TEXT NOT NULL,
                r_multiple TEXT,
                exit_reason TEXT NOT NULL,
                notes TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trades_date_mode
                ON trades (trade_date, mode);
            CREATE INDEX IF NOT EXISTS idx_signal_events_symbol_time
                ON signal_events (symbol, timestamp);
            CREATE INDEX IF NOT EXISTS idx_signal_events_timestamp
                ON signal_events (timestamp);

            CREATE TABLE IF NOT EXISTS open_positions (
                symbol TEXT PRIMARY KEY,
                entry_date TEXT NOT NULL,
                entry_price TEXT NOT NULL,
                stop_price TEXT NOT NULL,
                shares INTEGER NOT NULL,
                cost_basis TEXT NOT NULL,
                risk_amount TEXT NOT NULL,
                t0_stop_breached INTEGER NOT NULL,
                target_price TEXT,
                source TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS portfolio_state (
                mode TEXT PRIMARY KEY,
                starting_equity TEXT NOT NULL,
                equity TEXT NOT NULL,
                high_water_mark TEXT NOT NULL,
                realized_pnl TEXT NOT NULL,
                trades_closed INTEGER NOT NULL,
                halted INTEGER NOT NULL,
                halt_reason TEXT,
                risk_pct TEXT NOT NULL,
                max_positions INTEGER NOT NULL,
                max_drawdown_pct TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        self._migrate_daily_sessions_columns()
        self._conn.commit()

    def _migrate_daily_sessions_columns(self) -> None:
        """Apply idempotent additive migrations to legacy SQLite ``daily_sessions`` tables."""
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(daily_sessions)").fetchall()
        }
        if "open_notional_json" not in cols:
            self._conn.execute(
                "ALTER TABLE daily_sessions "
                "ADD COLUMN open_notional_json TEXT NOT NULL DEFAULT '{}'"
            )

    def close(self) -> None:
        self._conn.close()

    def _commit_if_not_in_tx(self) -> None:
        if self._in_transaction == 0:
            self._conn.commit()

    @contextmanager
    def transaction(self) -> Generator[None, None, None]:
        """Execute multiple journal writes atomically in a single SQLite transaction."""
        is_outer = self._in_transaction == 0
        if is_outer and not self._conn.in_transaction:
            self._conn.execute("BEGIN")
        self._in_transaction += 1
        try:
            yield
        except BaseException:
            self._in_transaction -= 1
            if is_outer and self._conn.in_transaction:
                self._conn.rollback()
            raise
        else:
            self._in_transaction -= 1
            if is_outer and self._conn.in_transaction:
                self._conn.commit()

    def __enter__(self) -> IntradayJournal:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def upsert_daily_session(self, state: DailySessionRiskState) -> None:
        """Persist or update a session risk snapshot using exact text-encoded ``Decimal``."""
        open_risk_serialized = json.dumps(
            {sym: str(amount) for sym, amount in state.open_risk_by_symbol.items()},
            sort_keys=True,
        )
        open_notional_serialized = json.dumps(
            {sym: str(amount) for sym, amount in state.open_notional_by_symbol.items()},
            sort_keys=True,
        )
        updated_at = datetime.now(_TAIPEI_TZ).isoformat()
        self._conn.execute(
            """
            INSERT INTO daily_sessions (
                trade_date, starting_equity, realized_pnl, open_risk_json,
                open_notional_json, trades_closed, halted, halt_reason,
                base_risk_pct, daily_max_loss_pct, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                starting_equity = excluded.starting_equity,
                realized_pnl = excluded.realized_pnl,
                open_risk_json = excluded.open_risk_json,
                open_notional_json = excluded.open_notional_json,
                trades_closed = excluded.trades_closed,
                halted = excluded.halted,
                halt_reason = excluded.halt_reason,
                base_risk_pct = excluded.base_risk_pct,
                daily_max_loss_pct = excluded.daily_max_loss_pct,
                updated_at = excluded.updated_at
            """,
            (
                state.trade_date.isoformat(),
                str(state.starting_equity),
                str(state.realized_pnl),
                open_risk_serialized,
                open_notional_serialized,
                state.trades_closed,
                int(state.halted),
                state.halt_reason,
                str(state.base_risk_pct),
                str(state.daily_max_loss_pct),
                updated_at,
            ),
        )
        self._commit_if_not_in_tx()

    def get_daily_session(self, trade_date: date) -> DailySessionRiskState | None:
        """Load the stored ``DailySessionRiskState`` for ``trade_date``, if present."""
        row = self._conn.execute(
            """
            SELECT trade_date, starting_equity, realized_pnl, open_risk_json,
                   open_notional_json, trades_closed, halted, halt_reason,
                   base_risk_pct, daily_max_loss_pct
            FROM daily_sessions
            WHERE trade_date = ?
            """,
            (trade_date.isoformat(),),
        ).fetchone()
        if row is None:
            return None

        raw_open_risk: dict[str, str] = json.loads(row["open_risk_json"])
        raw_open_notional: dict[str, str] = json.loads(row["open_notional_json"] or "{}")
        return DailySessionRiskState(
            trade_date=date.fromisoformat(row["trade_date"]),
            starting_equity=Decimal(row["starting_equity"]),
            realized_pnl=Decimal(row["realized_pnl"]),
            open_risk_by_symbol={sym: Decimal(val) for sym, val in raw_open_risk.items()},
            open_notional_by_symbol={
                sym: Decimal(val) for sym, val in raw_open_notional.items()
            },
            trades_closed=int(row["trades_closed"]),
            halted=bool(row["halted"]),
            halt_reason=row["halt_reason"],
            base_risk_pct=Decimal(row["base_risk_pct"]),
            daily_max_loss_pct=Decimal(row["daily_max_loss_pct"]),
        )

    def record_signal_event(
        self,
        timestamp: datetime,
        symbol: str,
        event_type: str,
        side: TradeSide | None = None,
        price: Decimal | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        """Append a state-machine or microstructure signal event to the ledger."""
        norm_symbol = normalize_tw_symbol(symbol)
        if price is not None:
            _require_finite_decimal("price", price)
        # Normalize tz-aware timestamps to Asia/Taipei so ISO text sorts and range-filters
        # chronologically against naive ``date``-boundary queries; instants are preserved.
        if timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(_TAIPEI_TZ)
        details_json = json.dumps(details or {}, default=_json_default, sort_keys=True)
        cursor = self._conn.execute(
            """
            INSERT INTO signal_events (timestamp, symbol, event_type, side, price, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp.isoformat(),
                norm_symbol,
                event_type,
                side.value if side is not None else None,
                str(price) if price is not None else None,
                details_json,
            ),
        )
        self._commit_if_not_in_tx()
        return int(cursor.lastrowid or 0)

    def list_signal_events(
        self,
        symbol: str | None = None,
        event_type: str | None = None,
        trade_date: date | None = None,
    ) -> list[dict[str, Any]]:
        """Query stored signal events ordered chronologically."""
        clauses: list[str] = []
        params: list[Any] = []
        if symbol is not None:
            clauses.append("symbol = ?")
            params.append(normalize_tw_symbol(symbol))
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if trade_date is not None:
            _validate_trade_date(trade_date)
            clauses.append("timestamp >= ? AND timestamp < ?")
            params.extend([trade_date.isoformat(), (trade_date + timedelta(days=1)).isoformat()])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT id, timestamp, symbol, event_type, side, price, details_json
            FROM signal_events
            {where}
            ORDER BY timestamp ASC, id ASC
            """,
            params,
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "timestamp": datetime.fromisoformat(r["timestamp"]),
                "symbol": r["symbol"],
                "event_type": r["event_type"],
                "side": TradeSide(r["side"]) if r["side"] is not None else None,
                "price": Decimal(r["price"]) if r["price"] is not None else None,
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]

    def upsert_open_position(
        self, position: OpenSwingPosition, *, source: str = "MANUAL"
    ) -> None:
        """Persist a cross-day swing position using exact text-encoded ``Decimal`` values."""
        updated_at = datetime.now(_TAIPEI_TZ).isoformat()
        self._conn.execute(
            """
            INSERT INTO open_positions (
                symbol, entry_date, entry_price, stop_price, shares,
                cost_basis, risk_amount, t0_stop_breached, target_price,
                source, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                entry_date = excluded.entry_date,
                entry_price = excluded.entry_price,
                stop_price = excluded.stop_price,
                shares = excluded.shares,
                cost_basis = excluded.cost_basis,
                risk_amount = excluded.risk_amount,
                t0_stop_breached = excluded.t0_stop_breached,
                target_price = excluded.target_price,
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (
                position.symbol,
                position.entry_date.isoformat(),
                str(position.entry_price),
                str(position.stop_price),
                position.shares,
                str(position.cost_basis),
                str(position.risk_amount),
                int(position.t0_stop_breached),
                str(position.target_price) if position.target_price is not None else None,
                source,
                updated_at,
            ),
        )
        self._commit_if_not_in_tx()

    def get_open_position(self, symbol: str) -> OpenSwingPosition | None:
        """Return the stored swing position for ``symbol``, or ``None`` if absent."""
        row = self._conn.execute(
            """
            SELECT symbol, entry_date, entry_price, stop_price, shares,
                   cost_basis, risk_amount, t0_stop_breached, target_price
            FROM open_positions
            WHERE symbol = ?
            """,
            (normalize_tw_symbol(symbol),),
        ).fetchone()
        if row is None:
            return None
        return OpenSwingPosition(
            symbol=row["symbol"],
            entry_date=date.fromisoformat(row["entry_date"]),
            entry_price=Decimal(row["entry_price"]),
            stop_price=Decimal(row["stop_price"]),
            shares=int(row["shares"]),
            cost_basis=Decimal(row["cost_basis"]),
            risk_amount=Decimal(row["risk_amount"]),
            t0_stop_breached=bool(row["t0_stop_breached"]),
            target_price=Decimal(row["target_price"]) if row["target_price"] else None,
        )

    def list_open_positions(self) -> list[OpenSwingPosition]:
        """Return all stored swing positions ordered by ``entry_date`` then symbol."""
        rows = self._conn.execute(
            """
            SELECT symbol, entry_date, entry_price, stop_price, shares,
                   cost_basis, risk_amount, t0_stop_breached, target_price
            FROM open_positions
            ORDER BY entry_date ASC, symbol ASC
            """
        ).fetchall()
        return [
            OpenSwingPosition(
                symbol=row["symbol"],
                entry_date=date.fromisoformat(row["entry_date"]),
                entry_price=Decimal(row["entry_price"]),
                stop_price=Decimal(row["stop_price"]),
                shares=int(row["shares"]),
                cost_basis=Decimal(row["cost_basis"]),
                risk_amount=Decimal(row["risk_amount"]),
                t0_stop_breached=bool(row["t0_stop_breached"]),
                target_price=Decimal(row["target_price"]) if row["target_price"] else None,
            )
            for row in rows
        ]

    def delete_open_position(self, symbol: str) -> bool:
        """Remove a stored swing position; return ``True`` if a row was deleted."""
        cursor = self._conn.execute(
            "DELETE FROM open_positions WHERE symbol = ?",
            (normalize_tw_symbol(symbol),),
        )
        self._commit_if_not_in_tx()
        return cursor.rowcount > 0

    def upsert_portfolio_state(
        self, state: PortfolioRiskState, *, mode: str = "swing"
    ) -> None:
        """Persist cross-day portfolio risk snapshot keyed by ``mode``.

        ``open_positions`` is derived from the ``open_positions`` table on read,
        so it is intentionally not serialized here.
        """
        updated_at = datetime.now(_TAIPEI_TZ).isoformat()
        self._conn.execute(
            """
            INSERT INTO portfolio_state (
                mode, starting_equity, equity, high_water_mark, realized_pnl,
                trades_closed, halted, halt_reason, risk_pct,
                max_positions, max_drawdown_pct, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(mode) DO UPDATE SET
                starting_equity = excluded.starting_equity,
                equity = excluded.equity,
                high_water_mark = excluded.high_water_mark,
                realized_pnl = excluded.realized_pnl,
                trades_closed = excluded.trades_closed,
                halted = excluded.halted,
                halt_reason = excluded.halt_reason,
                risk_pct = excluded.risk_pct,
                max_positions = excluded.max_positions,
                max_drawdown_pct = excluded.max_drawdown_pct,
                updated_at = excluded.updated_at
            """,
            (
                mode,
                str(state.starting_equity),
                str(state.equity),
                str(state.high_water_mark),
                str(state.realized_pnl),
                state.trades_closed,
                int(state.halted),
                state.halt_reason,
                str(state.risk_pct),
                state.max_positions,
                str(state.max_drawdown_pct),
                updated_at,
            ),
        )
        self._commit_if_not_in_tx()

    def get_portfolio_state(self, *, mode: str = "swing") -> PortfolioRiskState | None:
        """Load the portfolio snapshot for ``mode``, hydrating open positions from the table."""
        row = self._conn.execute(
            """
            SELECT starting_equity, equity, high_water_mark, realized_pnl,
                   trades_closed, halted, halt_reason, risk_pct,
                   max_positions, max_drawdown_pct
            FROM portfolio_state
            WHERE mode = ?
            """,
            (mode,),
        ).fetchone()
        if row is None:
            return None
        return PortfolioRiskState(
            starting_equity=Decimal(row["starting_equity"]),
            equity=Decimal(row["equity"]),
            high_water_mark=Decimal(row["high_water_mark"]),
            realized_pnl=Decimal(row["realized_pnl"]),
            open_positions={pos.symbol: pos for pos in self.list_open_positions()},
            trades_closed=int(row["trades_closed"]),
            halted=bool(row["halted"]),
            halt_reason=row["halt_reason"],
            risk_pct=Decimal(row["risk_pct"]),
            max_positions=int(row["max_positions"]),
            max_drawdown_pct=Decimal(row["max_drawdown_pct"]),
        )

    def record_trade(self, record: JournalTradeRecord) -> int:
        """Persist a completed intraday trade record and return its row id."""
        cursor = self._conn.execute(
            """
            INSERT INTO trades (
                trade_date, symbol, side, mode, entry_time, exit_time,
                entry_price, exit_price, stop_price, shares,
                gross_pnl, fees_and_tax, net_pnl, r_multiple, exit_reason, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.trade_date.isoformat(),
                record.symbol,
                record.side.value,
                record.mode,
                record.entry_time.isoformat(),
                record.exit_time.isoformat(),
                str(record.entry_price),
                str(record.exit_price),
                str(record.stop_price),
                record.shares,
                str(record.gross_pnl),
                str(record.fees_and_tax),
                str(record.net_pnl),
                str(record.r_multiple) if record.r_multiple is not None else None,
                record.exit_reason,
                record.notes,
            ),
        )
        self._commit_if_not_in_tx()
        return int(cursor.lastrowid or 0)

    def list_trades(
        self,
        days: int | None = None,
        mode: str | None = None,
        trade_date: date | None = None,
    ) -> list[JournalTradeRecord]:
        """Return trades ordered chronologically, filtered by rolling ``days``, ``mode``,
        and/or an exact ``trade_date`` (``days`` and ``trade_date`` are mutually exclusive)."""
        if days is not None and trade_date is not None:
            raise ValueError("days and trade_date are mutually exclusive")
        clauses: list[str] = []
        params: list[Any] = []

        if days is not None:
            if not isinstance(days, int) or isinstance(days, bool) or days < 1:
                raise ValueError(f"days must be a positive integer, got {days!r}")
            cutoff = datetime.now(_TAIPEI_TZ).date() - timedelta(days=days - 1)
            clauses.append("trade_date >= ?")
            params.append(cutoff.isoformat())

        if trade_date is not None:
            _validate_trade_date(trade_date)
            clauses.append("trade_date = ?")
            params.append(trade_date.isoformat())

        if mode is not None:
            clauses.append("mode = ?")
            params.append(mode)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT id, trade_date, symbol, side, mode, entry_time, exit_time,
                   entry_price, exit_price, stop_price, shares,
                   gross_pnl, fees_and_tax, net_pnl, r_multiple, exit_reason, notes
            FROM trades
            {where}
            ORDER BY trade_date ASC, exit_time ASC, id ASC
            """,
            params,
        ).fetchall()

        return [
            JournalTradeRecord(
                id=int(r["id"]),
                trade_date=date.fromisoformat(r["trade_date"]),
                symbol=r["symbol"],
                side=TradeSide(r["side"]),
                mode=r["mode"],
                entry_time=datetime.fromisoformat(r["entry_time"]),
                exit_time=datetime.fromisoformat(r["exit_time"]),
                entry_price=Decimal(r["entry_price"]),
                exit_price=Decimal(r["exit_price"]),
                stop_price=Decimal(r["stop_price"]),
                shares=int(r["shares"]),
                gross_pnl=Decimal(r["gross_pnl"]),
                fees_and_tax=Decimal(r["fees_and_tax"]),
                net_pnl=Decimal(r["net_pnl"]),
                r_multiple=Decimal(r["r_multiple"]) if r["r_multiple"] is not None else None,
                exit_reason=r["exit_reason"],
                notes=r["notes"],
            )
            for r in rows
        ]

    def summarize(
        self,
        days: int | None = None,
        mode: str | None = None,
    ) -> JournalSummary:
        """Compute exact ``Decimal`` performance metrics for the selected trades."""
        trades = self.list_trades(days=days, mode=mode)
        total_trades = len(trades)
        if total_trades == 0:
            return JournalSummary(
                total_trades=0,
                winning_trades=0,
                losing_trades=0,
                win_rate=_ZERO,
                gross_pnl=_ZERO,
                total_fees_and_tax=_ZERO,
                net_pnl=_ZERO,
                profit_factor=None,
                expectancy=_ZERO,
                max_drawdown=_ZERO,
                avg_r_multiple=None,
            )

        winning_trades = 0
        losing_trades = 0
        gross_pnl = _ZERO
        total_fees_and_tax = _ZERO
        net_pnl = _ZERO
        gross_profit = _ZERO
        gross_loss = _ZERO
        equity = _ZERO
        peak = _ZERO
        max_drawdown = _ZERO
        r_values: list[Decimal] = []

        for trade in trades:
            gross_pnl += trade.gross_pnl
            total_fees_and_tax += trade.fees_and_tax
            net_pnl += trade.net_pnl
            if trade.net_pnl > _ZERO:
                winning_trades += 1
                gross_profit += trade.net_pnl
            elif trade.net_pnl < _ZERO:
                losing_trades += 1
                gross_loss += -trade.net_pnl

            equity += trade.net_pnl
            if equity > peak:
                peak = equity
            drawdown = peak - equity
            if drawdown > max_drawdown:
                max_drawdown = drawdown

            if trade.r_multiple is not None:
                r_values.append(trade.r_multiple)

        total_dec = Decimal(total_trades)
        profit_factor = None if gross_loss == _ZERO else gross_profit / gross_loss
        avg_r = (
            None
            if not r_values
            else sum(r_values, _ZERO) / Decimal(len(r_values))
        )

        return JournalSummary(
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=Decimal(winning_trades) / total_dec,
            gross_pnl=gross_pnl,
            total_fees_and_tax=total_fees_and_tax,
            net_pnl=net_pnl,
            profit_factor=profit_factor,
            expectancy=net_pnl / total_dec,
            max_drawdown=max_drawdown,
            avg_r_multiple=avg_r,
        )

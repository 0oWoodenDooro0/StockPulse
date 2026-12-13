from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from stockpulse.config import Market
from stockpulse.journal.models import (
    BackfillSummary,
    DriftReport,
    DriftThresholds,
    PredictionRecord,
)
from stockpulse.market.calendar import TradingCalendar
from stockpulse.market.providers import MarketDataProvider
from stockpulse.storage.backend import StorageBackend

DRIFT_RECOMMENDATION_BANNER = (
    "⚠️ 模型準確率出現漂移，建議執行 stockcli train 透過 Colab 重訓"
)

logger = logging.getLogger(__name__)

JOURNAL_STORAGE_KEY = "journal/journal.db"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    market TEXT NOT NULL,
    symbol TEXT NOT NULL,
    price_1h REAL NOT NULL,
    model_version TEXT NOT NULL,
    p_up_1d REAL NOT NULL,
    p_up_5d REAL NOT NULL,
    expected_return_5d REAL NOT NULL,
    recommended_action TEXT NOT NULL,
    news_sentiment REAL,
    actual_ret_1d REAL,
    actual_ret_5d REAL,
    hit_1d INTEGER,
    hit_5d INTEGER,
    settled_1d_at TEXT,
    settled_5d_at TEXT,
    UNIQUE(trade_date, market, symbol)
);
"""

_UPSERT_SQL = """
INSERT INTO predictions (
    run_id, timestamp, trade_date, market, symbol, price_1h, model_version,
    p_up_1d, p_up_5d, expected_return_5d, recommended_action, news_sentiment,
    actual_ret_1d, actual_ret_5d, hit_1d, hit_5d, settled_1d_at, settled_5d_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(trade_date, market, symbol) DO UPDATE SET
    run_id = excluded.run_id,
    timestamp = excluded.timestamp,
    price_1h = excluded.price_1h,
    model_version = excluded.model_version,
    p_up_1d = excluded.p_up_1d,
    p_up_5d = excluded.p_up_5d,
    expected_return_5d = excluded.expected_return_5d,
    recommended_action = excluded.recommended_action,
    news_sentiment = excluded.news_sentiment,
    actual_ret_1d = COALESCE(excluded.actual_ret_1d, predictions.actual_ret_1d),
    actual_ret_5d = COALESCE(excluded.actual_ret_5d, predictions.actual_ret_5d),
    hit_1d = COALESCE(excluded.hit_1d, predictions.hit_1d),
    hit_5d = COALESCE(excluded.hit_5d, predictions.hit_5d),
    settled_1d_at = COALESCE(excluded.settled_1d_at, predictions.settled_1d_at),
    settled_5d_at = COALESCE(excluded.settled_5d_at, predictions.settled_5d_at);
"""


def is_friday_report_day(session_date: date) -> bool:
    """Return True when the given session date falls on a Friday."""
    return session_date.weekday() == 4


def _bool_to_int(value: bool | None) -> int | None:
    if value is None:
        return None
    return 1 if value else 0


def _int_to_bool(value: int | None) -> bool | None:
    if value is None:
        return None
    return bool(value)


def _dt_to_str(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _str_to_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


def _row_to_record(row: sqlite3.Row) -> PredictionRecord:
    return PredictionRecord(
        run_id=row["run_id"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        trade_date=date.fromisoformat(row["trade_date"]),
        market=Market(row["market"]),
        symbol=row["symbol"],
        price_1h=float(row["price_1h"]),
        model_version=row["model_version"],
        p_up_1d=float(row["p_up_1d"]),
        p_up_5d=float(row["p_up_5d"]),
        expected_return_5d=float(row["expected_return_5d"]),
        recommended_action=row["recommended_action"],
        news_sentiment=float(row["news_sentiment"]) if row["news_sentiment"] is not None else None,
        actual_ret_1d=float(row["actual_ret_1d"]) if row["actual_ret_1d"] is not None else None,
        actual_ret_5d=float(row["actual_ret_5d"]) if row["actual_ret_5d"] is not None else None,
        hit_1d=_int_to_bool(row["hit_1d"]),
        hit_5d=_int_to_bool(row["hit_5d"]),
        settled_1d_at=_str_to_dt(row["settled_1d_at"]),
        settled_5d_at=_str_to_dt(row["settled_5d_at"]),
    )


class PredictionJournal:
    """SQLite-backed prediction journal with idempotent upsert, backfill, and drift checks."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._ensure_schema()

    @contextmanager
    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE_SQL)

    def record_predictions(self, records: Sequence[PredictionRecord]) -> int:
        if not records:
            return 0
        rows = [
            (
                rec.run_id,
                rec.timestamp.isoformat(),
                rec.trade_date.isoformat(),
                rec.market.value,
                rec.symbol,
                rec.price_1h,
                rec.model_version,
                rec.p_up_1d,
                rec.p_up_5d,
                rec.expected_return_5d,
                rec.recommended_action,
                rec.news_sentiment,
                rec.actual_ret_1d,
                rec.actual_ret_5d,
                _bool_to_int(rec.hit_1d),
                _bool_to_int(rec.hit_5d),
                _dt_to_str(rec.settled_1d_at),
                _dt_to_str(rec.settled_5d_at),
            )
            for rec in records
        ]
        with self._connect() as conn:
            conn.executemany(_UPSERT_SQL, rows)
        return len(rows)

    def list_predictions(
        self,
        market: Market | None = None,
        limit: int | None = None,
    ) -> list[PredictionRecord]:
        query = "SELECT * FROM predictions"
        params: list[object] = []
        if market is not None:
            query += " WHERE market = ?"
            params.append(market.value)
        query += " ORDER BY trade_date DESC, timestamp DESC, symbol ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_record(row) for row in rows]

    def backfill_outcomes(
        self,
        market: Market,
        provider: MarketDataProvider,
        calendar: TradingCalendar,
        as_of_date: date,
        exchanges: dict[str, str] | None = None,
    ) -> BackfillSummary:
        with self._connect() as conn:
            unsettled_rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE market = ? AND (actual_ret_1d IS NULL OR actual_ret_5d IS NULL)
                ORDER BY trade_date ASC, symbol ASC
                """,
                (market.value,),
            ).fetchall()

        if not unsettled_rows:
            return BackfillSummary(market=market, as_of_date=as_of_date)

        records = [_row_to_record(row) for row in unsettled_rows]
        pending_1d: list[tuple[PredictionRecord, date]] = []
        pending_5d: list[tuple[PredictionRecord, date]] = []
        symbol_dates: dict[str, list[date]] = {}

        for rec in records:
            if rec.actual_ret_1d is None:
                t1 = _advance_trading_days(calendar, market, rec.trade_date, 1)
                if t1 <= as_of_date:
                    pending_1d.append((rec, t1))
                    symbol_dates.setdefault(rec.symbol, []).append(t1)
            if rec.actual_ret_5d is None:
                t5 = _advance_trading_days(calendar, market, rec.trade_date, 5)
                if t5 <= as_of_date:
                    pending_5d.append((rec, t5))
                    symbol_dates.setdefault(rec.symbol, []).append(t5)

        if not symbol_dates:
            return BackfillSummary(market=market, as_of_date=as_of_date)

        close_lookup: dict[str, dict[date, float]] = {}
        exchange_map = exchanges or {}
        for symbol, dates in symbol_dates.items():
            start_d = min(dates)
            end_d = max(dates)
            try:
                df = provider.fetch_daily_history(
                    symbol,
                    start=start_d,
                    end=end_d,
                    exchange=exchange_map.get(symbol, ""),
                )
                close_lookup[symbol] = _extract_close_prices(df)
            except Exception as exc:
                logger.warning(
                    "Failed to fetch daily history for %s (%s) [%s..%s]: %s",
                    symbol,
                    market.value,
                    start_d,
                    end_d,
                    exc,
                )
                close_lookup[symbol] = {}

        now = datetime.now(UTC).isoformat()
        settled_1d_count = 0
        settled_5d_count = 0
        skipped_missing_price_count = 0
        updates_1d: list[tuple[float, int, str, str, str, str]] = []
        updates_5d: list[tuple[float, int, str, str, str, str]] = []

        for rec, target_d in pending_1d:
            close = close_lookup.get(rec.symbol, {}).get(target_d)
            if close is None or rec.price_1h <= 0:
                logger.warning(
                    "Missing close price for %s (%s) on %s; leaving 1d outcome unsettled",
                    rec.symbol,
                    market.value,
                    target_d,
                )
                skipped_missing_price_count += 1
                continue
            ret = close / rec.price_1h - 1.0
            hit = (rec.p_up_1d >= 0.5) == (ret > 0.0)
            updates_1d.append(
                (ret, 1 if hit else 0, now, rec.trade_date.isoformat(), market.value, rec.symbol)
            )
            settled_1d_count += 1

        for rec, target_d in pending_5d:
            close = close_lookup.get(rec.symbol, {}).get(target_d)
            if close is None or rec.price_1h <= 0:
                logger.warning(
                    "Missing close price for %s (%s) on %s; leaving 5d outcome unsettled",
                    rec.symbol,
                    market.value,
                    target_d,
                )
                skipped_missing_price_count += 1
                continue
            ret = close / rec.price_1h - 1.0
            hit = (rec.p_up_5d >= 0.5) == (ret > 0.0)
            updates_5d.append(
                (ret, 1 if hit else 0, now, rec.trade_date.isoformat(), market.value, rec.symbol)
            )
            settled_5d_count += 1

        if updates_1d or updates_5d:
            with self._connect() as conn:
                if updates_1d:
                    conn.executemany(
                        """
                        UPDATE predictions
                        SET actual_ret_1d = ?, hit_1d = ?, settled_1d_at = ?
                        WHERE trade_date = ? AND market = ? AND symbol = ?
                        """,
                        updates_1d,
                    )
                if updates_5d:
                    conn.executemany(
                        """
                        UPDATE predictions
                        SET actual_ret_5d = ?, hit_5d = ?, settled_5d_at = ?
                        WHERE trade_date = ? AND market = ? AND symbol = ?
                        """,
                        updates_5d,
                    )

        return BackfillSummary(
            market=market,
            as_of_date=as_of_date,
            settled_1d_count=settled_1d_count,
            settled_5d_count=settled_5d_count,
            skipped_missing_price_count=skipped_missing_price_count,
        )

    def compute_drift_report(
        self,
        market: Market,
        as_of_date: date,
        window_trading_days: int = 20,
        thresholds: DriftThresholds | None = None,
        calendar: TradingCalendar | None = None,
    ) -> DriftReport:
        if window_trading_days <= 0:
            raise ValueError("window_trading_days must be positive")
        active_thresholds = thresholds or DriftThresholds()
        active_calendar = calendar or TradingCalendar()
        window_start = _window_start_date(
            active_calendar, market, as_of_date, window_trading_days
        )

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE market = ? AND trade_date >= ? AND trade_date <= ?
                ORDER BY trade_date ASC, symbol ASC
                """,
                (market.value, window_start.isoformat(), as_of_date.isoformat()),
            ).fetchall()

        records = [_row_to_record(row) for row in rows]
        settled_1d = [
            r for r in records if r.actual_ret_1d is not None and r.hit_1d is not None
        ]
        settled_5d = [
            r for r in records if r.actual_ret_5d is not None and r.hit_5d is not None
        ]

        sample_count_1d = len(settled_1d)
        sample_count_5d = len(settled_5d)

        hit_rate_1d = (
            sum(1 for r in settled_1d if r.hit_1d) / sample_count_1d
            if sample_count_1d > 0
            else None
        )
        hit_rate_5d = (
            sum(1 for r in settled_5d if r.hit_5d) / sample_count_5d
            if sample_count_5d > 0
            else None
        )
        brier_score_1d = (
            sum(
                (r.p_up_1d - (1.0 if (r.actual_ret_1d or 0.0) > 0.0 else 0.0)) ** 2
                for r in settled_1d
            )
            / sample_count_1d
            if sample_count_1d > 0
            else None
        )
        brier_score_5d = (
            sum(
                (r.p_up_5d - (1.0 if (r.actual_ret_5d or 0.0) > 0.0 else 0.0)) ** 2
                for r in settled_5d
            )
            / sample_count_5d
            if sample_count_5d > 0
            else None
        )
        ic_5d = _spearman_ic(
            [r.expected_return_5d for r in settled_5d],
            [float(r.actual_ret_5d) for r in settled_5d if r.actual_ret_5d is not None],
        )

        if sample_count_5d < active_thresholds.min_samples:
            return DriftReport(
                market=market,
                as_of_date=as_of_date,
                window_trading_days=window_trading_days,
                sample_count_1d=sample_count_1d,
                sample_count_5d=sample_count_5d,
                hit_rate_1d=hit_rate_1d,
                hit_rate_5d=hit_rate_5d,
                brier_score_1d=brier_score_1d,
                brier_score_5d=brier_score_5d,
                ic_5d=ic_5d,
                insufficient_data=True,
                drift_detected=False,
                breach_reasons=[],
                recommendation_banner=None,
            )

        breach_reasons: list[str] = []
        if hit_rate_5d is not None and hit_rate_5d < active_thresholds.min_hit_rate_5d:
            breach_reasons.append(
                f"5d hit rate {hit_rate_5d:.3f} < {active_thresholds.min_hit_rate_5d:.3f}"
            )
        if brier_score_5d is not None and brier_score_5d > active_thresholds.max_brier_5d:
            breach_reasons.append(
                f"5d Brier score {brier_score_5d:.3f} > {active_thresholds.max_brier_5d:.3f}"
            )
        if ic_5d is not None and ic_5d < active_thresholds.min_ic_5d:
            breach_reasons.append(
                f"5d IC {ic_5d:.3f} < {active_thresholds.min_ic_5d:.3f}"
            )

        drift_detected = len(breach_reasons) > 0
        return DriftReport(
            market=market,
            as_of_date=as_of_date,
            window_trading_days=window_trading_days,
            sample_count_1d=sample_count_1d,
            sample_count_5d=sample_count_5d,
            hit_rate_1d=hit_rate_1d,
            hit_rate_5d=hit_rate_5d,
            brier_score_1d=brier_score_1d,
            brier_score_5d=brier_score_5d,
            ic_5d=ic_5d,
            insufficient_data=False,
            drift_detected=drift_detected,
            breach_reasons=breach_reasons,
            recommendation_banner=DRIFT_RECOMMENDATION_BANNER if drift_detected else None,
        )

    def pull_from_storage(
        self,
        storage: StorageBackend,
        key: str = JOURNAL_STORAGE_KEY,
    ) -> bool:
        if not storage.exists(key):
            return False
        payload = storage.read_bytes(key)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.db_path.with_name(f".{self.db_path.name}.tmp")
        tmp_path.write_bytes(payload)
        tmp_path.replace(self.db_path)
        for suffix in ("-wal", "-shm"):
            Path(f"{self.db_path}{suffix}").unlink(missing_ok=True)
        self._ensure_schema()
        return True

    def push_to_storage(
        self,
        storage: StorageBackend,
        key: str = JOURNAL_STORAGE_KEY,
    ) -> None:
        self._ensure_schema()
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        storage.write_bytes(key, self.db_path.read_bytes())


def _window_start_date(
    calendar: TradingCalendar, market: Market, as_of_date: date, window_trading_days: int
) -> date:
    cal = calendar._calendar(market)
    end_session = cal.date_to_session(pd.Timestamp(as_of_date), direction="previous")
    sessions = cal.sessions[cal.sessions <= end_session]
    if len(sessions) < window_trading_days:
        return sessions[0].date()
    return sessions[-window_trading_days].date()


def _spearman_ic(preds: Sequence[float], actuals: Sequence[float]) -> float | None:
    if len(preds) < 2 or len(preds) != len(actuals):
        return None
    rx = pd.Series(preds, dtype="float64").rank(method="average")
    ry = pd.Series(actuals, dtype="float64").rank(method="average")
    dx = rx - rx.mean()
    dy = ry - ry.mean()
    denom = math.sqrt(float((dx * dx).sum()) * float((dy * dy).sum()))
    if denom == 0.0 or not math.isfinite(denom):
        return 0.0
    corr = float((dx * dy).sum()) / denom
    return corr if math.isfinite(corr) else 0.0


def _advance_trading_days(
    calendar: TradingCalendar, market: Market, start_date: date, steps: int
) -> date:
    current = start_date
    for _ in range(steps):
        current = calendar.next_trading_day(market, current)
    return current


def _extract_close_prices(df: pd.DataFrame) -> dict[date, float]:
    if df is None or df.empty or "date" not in df.columns or "close" not in df.columns:
        return {}
    prices: dict[date, float] = {}
    for _, row in df.iterrows():
        raw_date = row["date"]
        raw_close = row["close"]
        if pd.isna(raw_date) or pd.isna(raw_close):
            continue
        close_val = float(raw_close)
        if not math.isfinite(close_val) or close_val <= 0:
            continue
        if isinstance(raw_date, datetime):
            parsed_date = raw_date.date()
        elif isinstance(raw_date, date):
            parsed_date = raw_date
        else:
            parsed_date = date.fromisoformat(str(raw_date))
        prices[parsed_date] = close_val
    return prices

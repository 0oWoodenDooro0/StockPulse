from __future__ import annotations

from datetime import date, datetime

from pydantic import BaseModel, Field, field_validator

from stockpulse.config import Market, normalize_symbol


class PredictionRecord(BaseModel):
    """Single daily post-open prediction and optional 1d/5d settled outcomes."""

    run_id: str
    timestamp: datetime
    trade_date: date
    market: Market
    symbol: str
    price_1h: float
    model_version: str
    p_up_1d: float
    p_up_5d: float
    expected_return_5d: float
    recommended_action: str
    news_sentiment: float | None = None
    actual_ret_1d: float | None = None
    actual_ret_5d: float | None = None
    hit_1d: bool | None = None
    hit_5d: bool | None = None
    settled_1d_at: datetime | None = None
    settled_5d_at: datetime | None = None

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        return normalize_symbol(value)


class BackfillSummary(BaseModel):
    """Summary of 1-day and 5-day outcome backfill for a single market."""

    market: Market
    as_of_date: date
    settled_1d_count: int = 0
    settled_5d_count: int = 0
    skipped_missing_price_count: int = 0


class DriftThresholds(BaseModel):
    """Thresholds controlling rolling drift detection and minimum sample guard."""

    min_samples: int = Field(default=10, ge=1)
    min_hit_rate_5d: float = 0.50
    max_brier_5d: float = 0.25
    min_ic_5d: float = 0.02


class DriftReport(BaseModel):
    """Rolling prediction accuracy and calibration report for a market."""

    market: Market
    as_of_date: date
    window_trading_days: int
    sample_count_1d: int
    sample_count_5d: int
    hit_rate_1d: float | None = None
    hit_rate_5d: float | None = None
    brier_score_1d: float | None = None
    brier_score_5d: float | None = None
    ic_5d: float | None = None
    insufficient_data: bool
    drift_detected: bool
    breach_reasons: list[str] = Field(default_factory=list)
    recommendation_banner: str | None = None

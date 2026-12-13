from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field

from stockpulse.config import Market
from stockpulse.features.schema import IntradayConfirmation
from stockpulse.market.models import IntradaySnapshot
from stockpulse.risk import PositionRiskAssessment


class NewsItem(BaseModel):
    """Single grounded news article returned by Stage 1 search."""

    title: str
    summary: str
    url: str = ""
    published_at: str = ""
    sentiment_score: float = Field(ge=-2.0, le=2.0, allow_inf_nan=False)


class SymbolNewsDigest(BaseModel):
    """Per-symbol news catalyst digest and sentiment score in [-2, 2]."""

    symbol: str
    sentiment_score: float = Field(ge=-2.0, le=2.0, allow_inf_nan=False)
    catalysts: list[str] = Field(default_factory=list)
    items: list[NewsItem] = Field(default_factory=list)


class MarketNewsSummary(BaseModel):
    """Stage 1 output aggregating macro headlines and per-symbol news digests."""

    market: Market
    as_of_date: date
    macro_headlines: list[str] = Field(default_factory=list)
    overall_sentiment: float = Field(default=0.0, ge=-2.0, le=2.0, allow_inf_nan=False)
    symbol_digests: list[SymbolNewsDigest] = Field(default_factory=list)
    degraded: bool = False
    degraded_reason: str | None = None


class ShapDriver(BaseModel):
    """Single SHAP feature attribution driver for model explainability."""

    feature: str
    value: float
    shap_value: float
    direction: str


class SymbolAdvisoryContext(BaseModel):
    """Decoupled per-symbol input context passed to Stage 2 advisory synthesis."""

    market: Market
    symbol: str
    name: str = ""
    intraday_snapshot: IntradaySnapshot | None = None
    intraday_confirmation: IntradayConfirmation | None = None
    p_up_1d: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    p_up_5d: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    expected_return_5d: float = Field(allow_inf_nan=False)
    uncertainty: float = Field(ge=0.0, allow_inf_nan=False)
    shap_top5: list[ShapDriver] = Field(default_factory=list)
    risk_assessment: PositionRiskAssessment | None = None
    news_digest: SymbolNewsDigest | None = None


class HoldingAction(StrEnum):
    HOLD = "HOLD"
    ADD = "ADD"
    TRIM = "TRIM"
    STOP_LOSS = "STOP_LOSS"


class WatchlistAction(StrEnum):
    BUY_WATCH = "BUY_WATCH"
    WAIT = "WAIT"
    AVOID = "AVOID"


class HoldingRecommendation(BaseModel):
    """Stage 2 structured recommendation for an active holding position."""

    symbol: str
    action: HoldingAction
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rationale: str
    key_levels: list[str] = Field(default_factory=list)
    model_news_divergence: bool = False
    divergence_note: str | None = None
    override_note: str | None = None


class WatchlistRecommendation(BaseModel):
    """Stage 2 structured recommendation for a non-held watchlist symbol."""

    symbol: str
    action: WatchlistAction
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rationale: str
    trigger_condition: str = ""
    model_news_divergence: bool = False


class GuardrailOverrideRecord(BaseModel):
    """Audit record of a deterministic risk guardrail overriding an LLM action."""

    symbol: str
    original_action: HoldingAction
    enforced_action: HoldingAction
    reason: str


class AdvisoryReport(BaseModel):
    """Stage 2 structured advisory output after deterministic risk post-validation."""

    market: Market
    trade_date: date
    model_version: str
    market_overview: str
    risk_warnings: list[str] = Field(default_factory=list)
    holding_recommendations: list[HoldingRecommendation] = Field(default_factory=list)
    watchlist_recommendations: list[WatchlistRecommendation] = Field(default_factory=list)
    guardrail_overrides: list[GuardrailOverrideRecord] = Field(default_factory=list)
    news_degraded: bool = False

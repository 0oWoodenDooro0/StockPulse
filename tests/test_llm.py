from __future__ import annotations

import json
import logging
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest
from google.genai import types
from pydantic import ValidationError

from stockpulse.config import Market
from stockpulse.llm import (
    AdvisoryReport,
    GeminiAdvisoryClient,
    GuardrailOverrideRecord,
    HoldingAction,
    HoldingRecommendation,
    MarketNewsSummary,
    NewsItem,
    ShapDriver,
    SymbolAdvisoryContext,
    SymbolNewsDigest,
    WatchlistAction,
    WatchlistRecommendation,
    enforce_advisory_guardrails,
)
from stockpulse.risk import PositionRiskAssessment, RiskFlag


def test_stage1_news_schemas_valid_and_reject_invalid_sentiment() -> None:
    item = NewsItem(
        title="TSMC Q4 revenue beats estimates",
        summary="Strong AI chip demand lifts Q4 outlook.",
        url="https://example.com/tsmc",
        published_at="2026-12-13T09:00:00+08:00",
        sentiment_score=1.5,
    )
    digest = SymbolNewsDigest(
        symbol="2330",
        sentiment_score=1.5,
        catalysts=["AI demand", "N3 ramp"],
        items=[item],
    )
    summary = MarketNewsSummary(
        market=Market.TW,
        as_of_date=date(2026, 12, 13),
        macro_headlines=["TAIEX opens higher"],
        overall_sentiment=1.0,
        symbol_digests=[digest],
    )
    assert summary.degraded is False
    assert summary.degraded_reason is None
    assert summary.symbol_digests[0].symbol == "2330"

    with pytest.raises(ValidationError):
        NewsItem(
            title="Too bullish",
            summary="Invalid score",
            url="",
            published_at="",
            sentiment_score=2.5,
        )

    with pytest.raises(ValidationError):
        SymbolNewsDigest(
            symbol="2330",
            sentiment_score=-2.1,
            catalysts=[],
            items=[],
        )

    with pytest.raises(ValidationError):
        MarketNewsSummary(
            market=Market.US,
            as_of_date=date(2026, 12, 13),
            macro_headlines=[],
            overall_sentiment=float("nan"),
            symbol_digests=[],
        )


def test_stage2_and_context_schemas_valid_and_reject_invalid_confidence() -> None:
    ctx = SymbolAdvisoryContext(
        market=Market.US,
        symbol="NVDA",
        name="NVIDIA",
        intraday_snapshot=None,
        p_up_1d=0.62,
        p_up_5d=0.71,
        expected_return_5d=0.035,
        uncertainty=0.12,
        shap_top5=[
            ShapDriver(feature="ret_5d", value=0.04, shap_value=0.18, direction="up"),
        ],
        risk_assessment=None,
        news_digest=None,
    )
    assert ctx.symbol == "NVDA"

    holding_rec = HoldingRecommendation(
        symbol="NVDA",
        action=HoldingAction.ADD,
        confidence=0.8,
        rationale="Strong momentum and positive catalyst.",
        key_levels=["support: 130", "resistance: 145"],
        model_news_divergence=False,
        divergence_note=None,
    )
    watch_rec = WatchlistRecommendation(
        symbol="AAPL",
        action=WatchlistAction.BUY_WATCH,
        confidence=0.65,
        rationale="Consolidating near support.",
        trigger_condition="Break above 235 with volume",
        model_news_divergence=False,
    )
    report = AdvisoryReport(
        market=Market.US,
        trade_date=date(2026, 12, 13),
        model_version="v1",
        market_overview="US tech leads early session.",
        risk_warnings=[],
        holding_recommendations=[holding_rec],
        watchlist_recommendations=[watch_rec],
        guardrail_overrides=[
            GuardrailOverrideRecord(
                symbol="NVDA",
                original_action=HoldingAction.ADD,
                enforced_action=HoldingAction.HOLD,
                reason="Overweight",
            )
        ],
    )
    assert report.news_degraded is False

    with pytest.raises(ValidationError):
        HoldingRecommendation(
            symbol="NVDA",
            action=HoldingAction.HOLD,
            confidence=1.2,
            rationale="Invalid confidence",
            key_levels=[],
            model_news_divergence=False,
            divergence_note=None,
        )


def _make_assessment(
    symbol: str,
    flags: list[RiskFlag],
    forbid_add: bool,
    market: Market = Market.TW,
) -> PositionRiskAssessment:
    return PositionRiskAssessment(
        market=market,
        symbol=symbol,
        currency=market.default_currency,
        shares=Decimal("1000"),
        avg_cost=Decimal("100"),
        current_price=Decimal("90"),
        market_value=Decimal("90000"),
        total_cost=Decimal("100000"),
        unrealized_pnl=Decimal("-10000"),
        unrealized_pnl_pct=Decimal("-0.10"),
        position_weight=Decimal("0.30"),
        peak_price=Decimal("110"),
        drawdown_from_peak_pct=Decimal("-0.1818"),
        distance_to_stop_loss_pct=Decimal("-0.02"),
        flags=flags,
        forbid_add=forbid_add,
    )


def test_enforce_advisory_guardrails_overrides_and_preserves() -> None:
    report = AdvisoryReport(
        market=Market.TW,
        trade_date=date(2026, 12, 13),
        model_version="v1",
        market_overview="Mixed session.",
        holding_recommendations=[
            HoldingRecommendation(
                symbol="2330",
                action=HoldingAction.ADD,
                confidence=0.85,
                rationale="Model bullish despite drawdown.",
                key_levels=[],
                model_news_divergence=False,
            ),
            HoldingRecommendation(
                symbol="2317",
                action=HoldingAction.ADD,
                confidence=0.75,
                rationale="Overweight position.",
                key_levels=[],
                model_news_divergence=False,
            ),
            HoldingRecommendation(
                symbol="2454",
                action=HoldingAction.ADD,
                confidence=0.70,
                rationale="Trailing stop hit only.",
                key_levels=[],
                model_news_divergence=False,
            ),
            HoldingRecommendation(
                symbol="2881",
                action=HoldingAction.HOLD,
                confidence=0.60,
                rationale="Hold through volatility.",
                key_levels=[],
                model_news_divergence=False,
            ),
        ],
    )

    assessments = {
        "2330": _make_assessment("2330", [RiskFlag.STOP_LOSS_BREACHED], forbid_add=True),
        "2317": _make_assessment("2317", [RiskFlag.OVERWEIGHT], forbid_add=True),
        "2454": _make_assessment("2454", [RiskFlag.TRAILING_STOP_HIT], forbid_add=False),
        "2881": _make_assessment("2881", [RiskFlag.STOP_LOSS_BREACHED], forbid_add=True),
    }

    validated = enforce_advisory_guardrails(report, assessments)

    # Input report is not mutated
    assert report.holding_recommendations[0].action is HoldingAction.ADD
    assert report.guardrail_overrides == []

    by_sym = {r.symbol: r for r in validated.holding_recommendations}
    assert by_sym["2330"].action is HoldingAction.STOP_LOSS
    assert by_sym["2330"].override_note is not None
    assert "STOP_LOSS_BREACHED" in by_sym["2330"].override_note

    assert by_sym["2317"].action is HoldingAction.HOLD
    assert by_sym["2317"].override_note is not None
    assert "OVERWEIGHT" in by_sym["2317"].override_note

    # TRAILING_STOP_HIT alone does not forbid ADD
    assert by_sym["2454"].action is HoldingAction.ADD
    assert by_sym["2454"].override_note is None

    # Non-ADD actions are preserved even if STOP_LOSS_BREACHED
    assert by_sym["2881"].action is HoldingAction.HOLD
    assert by_sym["2881"].override_note is None

    assert len(validated.guardrail_overrides) == 2
    assert validated.guardrail_overrides[0].symbol == "2330"
    assert validated.guardrail_overrides[0].original_action is HoldingAction.ADD
    assert validated.guardrail_overrides[0].enforced_action is HoldingAction.STOP_LOSS
    assert validated.guardrail_overrides[1].symbol == "2317"
    assert validated.guardrail_overrides[1].original_action is HoldingAction.ADD
    assert validated.guardrail_overrides[1].enforced_action is HoldingAction.HOLD


def test_enforce_advisory_guardrails_accepts_sequence_and_normalizes_symbols() -> None:
    report = AdvisoryReport(
        market=Market.US,
        trade_date=date(2026, 12, 13),
        model_version="v1",
        market_overview="Flat.",
        holding_recommendations=[
            HoldingRecommendation(
                symbol=" nvda ",
                action=HoldingAction.ADD,
                confidence=0.9,
                rationale="Dip buy.",
                key_levels=[],
                model_news_divergence=False,
            )
        ],
    )
    assessments = [
        _make_assessment("NVDA", [RiskFlag.STOP_LOSS_BREACHED], forbid_add=True, market=Market.US)
    ]

    validated = enforce_advisory_guardrails(report, assessments)
    assert validated.holding_recommendations[0].action is HoldingAction.STOP_LOSS
    assert len(validated.guardrail_overrides) == 1
    assert validated.guardrail_overrides[0].symbol == "NVDA"


class _FakeModels:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeGenAIClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.models = _FakeModels(outcomes)


def test_fetch_news_digest_uses_google_search_grounding_and_parses_fenced_json() -> None:
    payload = {
        "market": "TW",
        "as_of_date": "2026-12-13",
        "macro_headlines": ["TAIEX rises on semiconductor strength"],
        "overall_sentiment": 1.2,
        "symbol_digests": [
            {
                "symbol": "2330",
                "sentiment_score": 1.5,
                "catalysts": ["AI server orders"],
                "items": [
                    {
                        "title": "TSMC demand strong",
                        "summary": "N3 utilization remains full.",
                        "url": "https://example.com/1",
                        "published_at": "2026-12-13",
                        "sentiment_score": 1.5,
                    }
                ],
            }
        ],
    }
    fake = _FakeGenAIClient([SimpleNamespace(text=f"```json\n{json.dumps(payload)}\n```")])
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
        max_retries=3,
        backoff_seconds=0.0,
    )

    summary = client.fetch_news_digest(
        market=Market.TW,
        trade_date=date(2026, 12, 13),
        symbols=["2330"],
    )

    assert summary.degraded is False
    assert summary.overall_sentiment == 1.2
    assert len(summary.symbol_digests) == 1
    assert summary.symbol_digests[0].symbol == "2330"

    assert len(fake.models.calls) == 1
    call = fake.models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    cfg = call["config"]
    assert isinstance(cfg, types.GenerateContentConfig)
    assert cfg.tools is not None
    assert len(cfg.tools) == 1
    assert cfg.tools[0].google_search is not None


def test_fetch_news_digest_retries_transient_errors_then_succeeds() -> None:
    payload = {
        "market": "US",
        "as_of_date": "2026-12-13",
        "macro_headlines": ["Fed holds steady"],
        "overall_sentiment": 0.5,
        "symbol_digests": [],
    }
    fake = _FakeGenAIClient(
        [
            RuntimeError("503 Service Unavailable"),
            TimeoutError("Request timed out"),
            SimpleNamespace(text=json.dumps(payload)),
        ]
    )
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
        max_retries=3,
        backoff_seconds=0.0,
    )

    summary = client.fetch_news_digest(
        market=Market.US,
        trade_date=date(2026, 12, 13),
        symbols=["NVDA"],
    )

    assert summary.degraded is False
    assert summary.overall_sentiment == 0.5
    assert len(fake.models.calls) == 3


def test_fetch_news_digest_degrades_gracefully_and_logs_warning_on_exhaustion(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = _FakeGenAIClient(
        [
            RuntimeError("Search quota exceeded"),
            RuntimeError("Search quota exceeded"),
        ]
    )
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
        max_retries=2,
        backoff_seconds=0.0,
    )

    with caplog.at_level(logging.WARNING):
        summary = client.fetch_news_digest(
            market=Market.TW,
            trade_date=date(2026, 12, 13),
            symbols=["2330", "2317"],
        )

    assert summary.degraded is True
    assert summary.market is Market.TW
    assert summary.as_of_date == date(2026, 12, 13)
    assert summary.symbol_digests == []
    assert summary.degraded_reason is not None
    assert "Search quota exceeded" in summary.degraded_reason
    assert any('status="DEGRADED"' in rec.getMessage() for rec in caplog.records)


def test_fetch_news_digest_rejects_invalid_sentiment_and_degrades(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad_payload = {
        "market": "US",
        "as_of_date": "2026-12-13",
        "macro_headlines": [],
        "overall_sentiment": 9.9,
        "symbol_digests": [],
    }
    fake = _FakeGenAIClient([SimpleNamespace(text=json.dumps(bad_payload))])
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
        max_retries=1,
        backoff_seconds=0.0,
    )

    with caplog.at_level(logging.WARNING):
        summary = client.fetch_news_digest(
            market=Market.US,
            trade_date=date(2026, 12, 13),
            symbols=["NVDA"],
        )

    assert summary.degraded is True
    assert summary.overall_sentiment == 0.0
    assert any('status="DEGRADED"' in rec.getMessage() for rec in caplog.records)


def test_synthesize_advisory_disables_search_tool_and_enforces_guardrails() -> None:
    llm_report = {
        "market": "TW",
        "trade_date": "2026-12-13",
        "model_version": "tw-v1",
        "market_overview": "Semiconductors bounce.",
        "risk_warnings": ["2330 breached stop loss"],
        "holding_recommendations": [
            {
                "symbol": "2330",
                "action": "ADD",
                "confidence": 0.88,
                "rationale": "Strong rebound expected.",
                "key_levels": ["950", "1020"],
                "model_news_divergence": False,
                "divergence_note": None,
            },
            {
                "symbol": "2317",
                "action": "ADD",
                "confidence": 0.72,
                "rationale": "Momentum continues.",
                "key_levels": ["180"],
                "model_news_divergence": True,
                "divergence_note": "Model bullish, news neutral.",
            },
        ],
        "watchlist_recommendations": [
            {
                "symbol": "2454",
                "action": "BUY_WATCH",
                "confidence": 0.7,
                "rationale": "Breakout setup.",
                "trigger_condition": "Volume > 1.5x",
                "model_news_divergence": False,
            }
        ],
        "guardrail_overrides": [],
        "news_degraded": False,
    }
    fake = _FakeGenAIClient([SimpleNamespace(text=json.dumps(llm_report))])
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
    )

    contexts = [
        SymbolAdvisoryContext(
            market=Market.TW,
            symbol="2330",
            name="TSMC",
            p_up_1d=0.65,
            p_up_5d=0.72,
            expected_return_5d=0.04,
            uncertainty=0.10,
            shap_top5=[ShapDriver(feature="ret_5d", value=0.03, shap_value=0.15, direction="up")],
            risk_assessment=_make_assessment(
                "2330", [RiskFlag.STOP_LOSS_BREACHED], forbid_add=True
            ),
        ),
        SymbolAdvisoryContext(
            market=Market.TW,
            symbol="2317",
            name="Hon Hai",
            p_up_1d=0.60,
            p_up_5d=0.68,
            expected_return_5d=0.03,
            uncertainty=0.12,
            risk_assessment=_make_assessment("2317", [RiskFlag.OVERWEIGHT], forbid_add=True),
        ),
    ]
    degraded_news = MarketNewsSummary(
        market=Market.TW,
        as_of_date=date(2026, 12, 13),
        degraded=True,
        degraded_reason="timeout",
    )

    report = client.synthesize_advisory(
        market=Market.TW,
        trade_date=date(2026, 12, 13),
        model_version="tw-v1",
        contexts=contexts,
        news_summary=degraded_news,
    )

    assert len(fake.models.calls) == 1
    call = fake.models.calls[0]
    assert call["model"] == "gemini-2.5-pro"
    cfg = call["config"]
    assert isinstance(cfg, types.GenerateContentConfig)
    assert cfg.tools is None
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_schema is AdvisoryReport

    assert report.news_degraded is True
    by_sym = {r.symbol: r for r in report.holding_recommendations}
    assert by_sym["2330"].action is HoldingAction.STOP_LOSS
    assert by_sym["2317"].action is HoldingAction.HOLD
    assert len(report.guardrail_overrides) == 2


@pytest.mark.parametrize(
    "bad_response",
    [
        SimpleNamespace(text=""),
        SimpleNamespace(text="   "),
        SimpleNamespace(text="{not valid json"),
        SimpleNamespace(text=json.dumps({"market": "TW"})),
    ],
)
def test_synthesize_advisory_rejects_empty_or_malformed_response(
    bad_response: object,
) -> None:
    fake = _FakeGenAIClient([bad_response])
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
    )
    news = MarketNewsSummary(market=Market.TW, as_of_date=date(2026, 12, 13))

    with pytest.raises((ValueError, ValidationError)):
        client.synthesize_advisory(
            market=Market.TW,
            trade_date=date(2026, 12, 13),
            model_version="tw-v1",
            contexts=[],
            news_summary=news,
        )


def test_synthesize_advisory_sanitizes_nan_in_intraday_confirmation() -> None:
    from stockpulse.features.schema import IntradayConfirmation

    raw_report = AdvisoryReport(
        market=Market.TW,
        trade_date=date(2026, 12, 13),
        model_version="tw-v1",
        market_overview="Neutral",
    )
    fake = _FakeGenAIClient([SimpleNamespace(text=raw_report.model_dump_json())])
    client = GeminiAdvisoryClient(
        news_model="gemini-2.5-flash",
        synthesis_model="gemini-2.5-pro",
        client=fake,
    )
    ctx = SymbolAdvisoryContext(
        market=Market.TW,
        symbol="2330",
        p_up_1d=0.6,
        p_up_5d=0.65,
        expected_return_5d=0.02,
        uncertainty=0.05,
        intraday_confirmation=IntradayConfirmation(
            gap_from_prev_close_pct=0.01,
            change_from_open_pct=0.015,
            intraday_range_position=0.8,
            relative_volume_1h_20d=float("nan"),
        ),
    )
    client.synthesize_advisory(
        market=Market.TW,
        trade_date=date(2026, 12, 13),
        model_version="tw-v1",
        contexts=[ctx],
        news_summary=MarketNewsSummary(market=Market.TW, as_of_date=date(2026, 12, 13)),
    )
    prompt = fake.models.calls[0]["contents"]
    json_str = prompt.split("\n\n", 1)[1]
    assert "NaN" not in json_str
    parsed = json.loads(json_str, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["contexts"][0]["intraday_confirmation"]["relative_volume_1h_20d"] is None


def test_stage1_normalizes_verbose_market_string_from_grounding() -> None:
    payload = json.dumps(
        {
            "market": "TW (XTAI)",
            "as_of_date": "2026-12-11",
            "macro_headlines": ["TSMC monthly sales rose 15% YoY"],
            "overall_sentiment": 1.0,
            "symbol_digests": [
                {
                    "symbol": "2330",
                    "sentiment_score": 1.2,
                    "catalysts": ["Strong AI foundry demand"],
                    "items": [],
                }
            ],
        }
    )
    fake = _FakeGenAIClient([SimpleNamespace(text=payload)])
    client = GeminiAdvisoryClient(
        news_model="gemini-3.5-flash-lite",
        synthesis_model="gemini-3.8-flash",
        client=fake,
        max_retries=1,
        backoff_seconds=0.0,
    )
    summary = client.fetch_news_digest(Market.TW, date(2026, 12, 11), ["2330"])
    assert summary.degraded is False
    assert summary.market is Market.TW
    assert summary.macro_headlines == ["TSMC monthly sales rose 15% YoY"]


def test_stage2_prompt_and_system_instruction_require_traditional_chinese() -> None:
    raw_report = AdvisoryReport(
        market=Market.TW,
        trade_date=date(2026, 12, 11),
        model_version="tw-v1",
        market_overview="台股受科技股拉回影響開低走低。",
    )
    fake = _FakeGenAIClient([SimpleNamespace(text=raw_report.model_dump_json())])
    client = GeminiAdvisoryClient(
        news_model="gemini-3.5-flash-lite",
        synthesis_model="gemini-3.8-flash",
        client=fake,
    )
    client.synthesize_advisory(
        market=Market.TW,
        trade_date=date(2026, 12, 11),
        model_version="tw-v1",
        contexts=[],
        news_summary=MarketNewsSummary(market=Market.TW, as_of_date=date(2026, 12, 11)),
    )

    call = fake.models.calls[0]
    sys_inst = call["config"].system_instruction
    prompt = call["contents"]
    assert "Traditional Chinese" in sys_inst
    assert "繁體中文" in sys_inst
    assert "Traditional Chinese" in prompt or "繁體中文" in prompt

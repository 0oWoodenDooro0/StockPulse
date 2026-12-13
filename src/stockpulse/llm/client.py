from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Sequence
from datetime import date
from typing import Any

from google import genai
from google.genai import types

from stockpulse.config import Market, normalize_symbol
from stockpulse.llm.guardrails import enforce_advisory_guardrails
from stockpulse.llm.schemas import (
    AdvisoryReport,
    MarketNewsSummary,
    SymbolAdvisoryContext,
)
from stockpulse.risk import PositionRiskAssessment

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _sanitize_json_value(value: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict RFC 8259 JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


def _extract_json_text(raw_text: str) -> str:
    stripped = raw_text.strip()
    match = _JSON_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


class GeminiAdvisoryClient:
    """Two-stage Gemini API pipeline (Stage 1 Grounded News -> Stage 2 Structured Advisory)."""

    def __init__(
        self,
        news_model: str,
        synthesis_model: str,
        api_key: str = "",
        client: Any | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.news_model = news_model
        self.synthesis_model = synthesis_model
        self.max_retries = max(1, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        if client is not None:
            self._client = client
        elif api_key:
            self._client = genai.Client(api_key=api_key)
        else:
            self._client = genai.Client()

    def fetch_news_digest(
        self,
        market: Market,
        trade_date: date,
        symbols: Sequence[str],
    ) -> MarketNewsSummary:
        """Stage 1: Fetch grounded market & symbol news via Flash + GoogleSearch tool.

        Retries transient failures with exponential backoff. If all attempts fail,
        logs a structured warning (status="DEGRADED") and returns a degraded
        ``MarketNewsSummary`` instead of crashing the pipeline.
        """
        norm_symbols = [normalize_symbol(s) for s in symbols]
        prompt = self._build_stage1_prompt(market, trade_date, norm_symbols)
        config = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
            system_instruction=(
                "You are a financial news analyst. Return strictly valid JSON matching the "
                "requested MarketNewsSummary schema. Sentiment scores must be in [-2.0, 2.0]."
            ),
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.news_model,
                    contents=prompt,
                    config=config,
                )
                return self._parse_stage1_response(response, market, trade_date)
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries - 1 and self.backoff_seconds > 0:
                    time.sleep(self.backoff_seconds * (2**attempt))

        reason = str(last_exc) if last_exc is not None else "Unknown Stage 1 failure"
        logger.warning(
            'Stage 1 news grounding failed; continuing with degraded digest '
            'status="DEGRADED" market=%s trade_date=%s symbols=%d reason=%r',
            market.value,
            trade_date.isoformat(),
            len(norm_symbols),
            reason,
        )
        return MarketNewsSummary(
            market=market,
            as_of_date=trade_date,
            macro_headlines=[],
            overall_sentiment=0.0,
            symbol_digests=[],
            degraded=True,
            degraded_reason=reason,
        )

    def synthesize_advisory(
        self,
        market: Market,
        trade_date: date,
        model_version: str,
        contexts: Sequence[SymbolAdvisoryContext],
        news_summary: MarketNewsSummary,
    ) -> AdvisoryReport:
        """Stage 2: Synthesize structured advisory via Pro (no search tools) + risk guardrails."""
        prompt = self._build_stage2_prompt(
            market=market,
            trade_date=trade_date,
            model_version=model_version,
            contexts=contexts,
            news_summary=news_summary,
        )
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AdvisoryReport,
            temperature=0.1,
            tools=None,
            system_instruction=(
                "You are a disciplined short-swing equity advisor. Synthesize quantitative "
                "model predictions, SHAP attributions, deterministic risk assessments, and "
                "news digests into the AdvisoryReport JSON schema. Never recommend ADD when "
                "forbid_add is true. Write all narrative text fields (market_overview, "
                "risk_warnings, rationale, key_levels, trigger_condition, divergence_note) "
                "strictly in Traditional Chinese (繁體中文, Taiwan financial terminology), "
                "while keeping JSON keys, enum action values, and ticker symbols unchanged."
            ),
        )

        response = self._client.models.generate_content(
            model=self.synthesis_model,
            contents=prompt,
            config=config,
        )
        report = self._parse_stage2_response(response)
        if news_summary.degraded and not report.news_degraded:
            report = report.model_copy(update={"news_degraded": True})

        risk_assessments: dict[str, PositionRiskAssessment] = {
            normalize_symbol(ctx.symbol): ctx.risk_assessment
            for ctx in contexts
            if ctx.risk_assessment is not None
        }
        return enforce_advisory_guardrails(report, risk_assessments)

    def _parse_stage1_response(
        self,
        response: Any,
        market: Market,
        trade_date: date,
    ) -> MarketNewsSummary:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, MarketNewsSummary):
            return parsed
        if isinstance(parsed, dict):
            return MarketNewsSummary.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Empty Stage 1 Gemini response")

        cleaned = _extract_json_text(raw_text)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Stage 1 Gemini response JSON must be an object")
        # Authoritative market/date prevents LLM formatting quirks (e.g. "TW (XTAI)")
        data["market"] = market.value
        data["as_of_date"] = trade_date.isoformat()
        return MarketNewsSummary.model_validate(data)

    def _parse_stage2_response(self, response: Any) -> AdvisoryReport:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, AdvisoryReport):
            return parsed
        if isinstance(parsed, dict):
            return AdvisoryReport.model_validate(parsed)

        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Empty Stage 2 Gemini response")

        cleaned = _extract_json_text(raw_text)
        return AdvisoryReport.model_validate_json(cleaned)

    @staticmethod
    def _build_stage1_prompt(
        market: Market,
        trade_date: date,
        symbols: Sequence[str],
    ) -> str:
        symbol_list = ", ".join(symbols) if symbols else "(none)"
        return (
            f"Market: {market.value} ({market.calendar_code})\n"
            f"Trade Date: {trade_date.isoformat()}\n"
            f"Symbols: {symbol_list}\n\n"
            "Search for today's macro headlines and symbol-specific catalysts/news. "
            "Respond with a JSON object containing: market, as_of_date, macro_headlines, "
            "overall_sentiment (-2 to 2), and symbol_digests (list of {symbol, sentiment_score, "
            "catalysts, items: [{title, summary, url, published_at, sentiment_score}]})."
        )

    @staticmethod
    def _build_stage2_prompt(
        market: Market,
        trade_date: date,
        model_version: str,
        contexts: Sequence[SymbolAdvisoryContext],
        news_summary: MarketNewsSummary,
    ) -> str:
        payload = {
            "market": market.value,
            "trade_date": trade_date.isoformat(),
            "model_version": model_version,
            "news_summary": news_summary.model_dump(mode="json"),
            "contexts": [ctx.model_dump(mode="json") for ctx in contexts],
        }
        return (
            "Generate a structured short-swing (1-5 trading days) AdvisoryReport in "
            "Traditional Chinese (繁體中文) for all narrative fields from the "
            "following quantitative predictions, risk assessments, and news summary:\n\n"
            + json.dumps(_sanitize_json_value(payload), ensure_ascii=False, allow_nan=False)
        )

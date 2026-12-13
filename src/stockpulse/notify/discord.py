from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import httpx

from stockpulse.config import normalize_symbol
from stockpulse.journal.models import DriftReport
from stockpulse.llm.schemas import (
    AdvisoryReport,
    HoldingRecommendation,
    SymbolAdvisoryContext,
    WatchlistRecommendation,
)

MAX_EMBEDS_PER_MESSAGE = 10
MAX_TOTAL_CHARS_PER_MESSAGE = 6000
MAX_FIELDS_PER_EMBED = 25
MAX_FIELD_NAME_LEN = 256
MAX_FIELD_VALUE_LEN = 1024
MAX_TITLE_LEN = 256
MAX_DESCRIPTION_LEN = 4096
MAX_FOOTER_LEN = 2048

DRIFT_WARNING_BANNER = "⚠️ 模型準確率出現漂移，建議執行 stockcli train 透過 Colab 重訓"

logger = logging.getLogger(__name__)

COLOR_OVERVIEW = 0x2B6CB0
COLOR_WARNING = 0xDD6B20
COLOR_HOLDINGS = 0x2F855A
COLOR_WATCHLIST = 0x3182CE
COLOR_DRIFT_OK = 0x38A169
COLOR_DRIFT_ALERT = 0xE53E3E


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len <= 3:
        return text[:max_len]
    return text[: max_len - 3] + "..."


def _embed_char_count(embed: dict[str, Any]) -> int:
    total = len(embed.get("title", "")) + len(embed.get("description", ""))
    footer = embed.get("footer")
    if isinstance(footer, dict):
        total += len(footer.get("text", ""))
    author = embed.get("author")
    if isinstance(author, dict):
        total += len(author.get("name", ""))
    for field in embed.get("fields", []):
        total += len(field.get("name", "")) + len(field.get("value", ""))
    return total


def _sanitize_field(field: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": _truncate(str(field.get("name", "")) or "-", MAX_FIELD_NAME_LEN),
        "value": _truncate(str(field.get("value", "")) or "-", MAX_FIELD_VALUE_LEN),
        "inline": bool(field.get("inline", False)),
    }


def _sanitize_embed(embed: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = dict(embed)
    if "title" in sanitized:
        sanitized["title"] = _truncate(str(sanitized["title"]), MAX_TITLE_LEN)
    if "description" in sanitized:
        sanitized["description"] = _truncate(str(sanitized["description"]), MAX_DESCRIPTION_LEN)
    if "footer" in sanitized and isinstance(sanitized["footer"], dict):
        footer = dict(sanitized["footer"])
        if "text" in footer:
            footer["text"] = _truncate(str(footer["text"]), MAX_FOOTER_LEN)
        sanitized["footer"] = footer
    if "fields" in sanitized:
        sanitized["fields"] = [_sanitize_field(f) for f in sanitized["fields"]]
    return sanitized


def _split_fields_into_embeds(
    base_title: str,
    color: int,
    fields: list[dict[str, Any]],
    footer_text: str = "",
) -> list[dict[str, Any]]:
    if not fields:
        return []
    sanitized_fields = [_sanitize_field(f) for f in fields]
    title_budget = min(MAX_TITLE_LEN, len(base_title) + 12)
    footer_budget = min(MAX_FOOTER_LEN, len(footer_text))
    overhead = title_budget + footer_budget

    groups: list[list[dict[str, Any]]] = []
    current_group: list[dict[str, Any]] = []
    current_chars = overhead

    for field in sanitized_fields:
        field_chars = len(field["name"]) + len(field["value"])
        would_exceed_count = len(current_group) >= MAX_FIELDS_PER_EMBED
        would_exceed_chars = current_group and (
            current_chars + field_chars > MAX_TOTAL_CHARS_PER_MESSAGE
        )
        if would_exceed_count or would_exceed_chars:
            groups.append(current_group)
            current_group = []
            current_chars = overhead
        current_group.append(field)
        current_chars += field_chars

    if current_group:
        groups.append(current_group)

    embeds: list[dict[str, Any]] = []
    total_pages = len(groups)
    for idx, group in enumerate(groups, start=1):
        title = base_title if total_pages == 1 else f"{base_title} ({idx}/{total_pages})"
        embed: dict[str, Any] = {
            "title": title,
            "color": color,
            "fields": group,
        }
        if footer_text:
            embed["footer"] = {"text": footer_text}
        embeds.append(_sanitize_embed(embed))
    return embeds


def _pack_embeds_into_payloads(embeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not embeds:
        return []
    payloads: list[dict[str, Any]] = []
    current_embeds: list[dict[str, Any]] = []
    current_chars = 0

    for embed in embeds:
        clean_embed = _sanitize_embed(embed)
        embed_chars = _embed_char_count(clean_embed)
        would_exceed_count = len(current_embeds) >= MAX_EMBEDS_PER_MESSAGE
        would_exceed_chars = current_embeds and (
            current_chars + embed_chars > MAX_TOTAL_CHARS_PER_MESSAGE
        )
        if would_exceed_count or would_exceed_chars:
            payloads.append({"embeds": current_embeds})
            current_embeds = []
            current_chars = 0
        current_embeds.append(clean_embed)
        current_chars += embed_chars

    if current_embeds:
        payloads.append({"embeds": current_embeds})
    return payloads


def _build_overview_embeds(report: AdvisoryReport) -> list[dict[str, Any]]:
    warning_fields: list[dict[str, Any]] = []
    if report.news_degraded:
        warning_fields.append(
            {
                "name": "⚠️ News Grounding Degraded",
                "value": (
                    "Stage 1 news search failed; advisory generated with degraded news context."
                ),
                "inline": False,
            }
        )
    if report.risk_warnings:
        warnings_text = "\n".join(f"• {w}" for w in report.risk_warnings)
        warning_fields.append(
            {
                "name": "Macro & Portfolio Risk Warnings",
                "value": warnings_text,
                "inline": False,
            }
        )
    title = (
        f"📊 StockPulse {report.market.value} Post-Open Advisory "
        f"({report.trade_date.isoformat()})"
    )
    color = COLOR_WARNING if report.news_degraded else COLOR_OVERVIEW
    overview = _sanitize_embed(
        {
            "title": title,
            "description": report.market_overview or "No market overview provided.",
            "color": color,
            "fields": warning_fields,
            "footer": {"text": f"Model: {report.model_version}"},
        }
    )
    if _embed_char_count(overview) <= MAX_TOTAL_CHARS_PER_MESSAGE:
        return [overview]

    # Split warning fields into follow-up embed(s) if combined size exceeds 6000 chars.
    overview_only = _sanitize_embed(
        {
            "title": title,
            "description": report.market_overview or "No market overview provided.",
            "color": color,
            "fields": [],
            "footer": {"text": f"Model: {report.model_version}"},
        }
    )
    extra = _split_fields_into_embeds(
        base_title=f"⚠️ Risk & Status Warnings ({report.market.value})",
        color=COLOR_WARNING,
        fields=warning_fields,
    )
    return [overview_only, *extra]


def _format_holding_field(
    rec: HoldingRecommendation,
    ctx: SymbolAdvisoryContext | None,
) -> dict[str, Any]:
    badges: list[str] = [rec.action.value]
    if rec.override_note:
        badges.append("🛡️ GUARDRAIL OVERRIDE")
    if rec.model_news_divergence:
        badges.append("⚡ DIVERGENCE")

    name_prefix = f"{rec.symbol}"
    if ctx is not None and ctx.name and ctx.name != ctx.symbol:
        name_prefix = f"{rec.symbol} ({ctx.name})"
    field_name = f"{name_prefix} | {' · '.join(badges)}"

    lines: list[str] = [f"Action: **{rec.action.value}** (Conf: {rec.confidence:.0%})"]
    if ctx is not None:
        price_str = (
            f"{ctx.intraday_snapshot.price_1h}"
            if ctx.intraday_snapshot is not None
            else (
                f"{ctx.risk_assessment.current_price}"
                if ctx.risk_assessment is not None
                else "N/A"
            )
        )
        if ctx.risk_assessment is not None:
            pnl_pct = float(ctx.risk_assessment.unrealized_pnl_pct)
            flags_str = (
                ", ".join(f.value for f in ctx.risk_assessment.flags)
                if ctx.risk_assessment.flags
                else "NONE"
            )
            lines.append(f"1h Price: {price_str} | PnL: {pnl_pct:+.2%} | Flags: [{flags_str}]")
        else:
            lines.append(f"1h Price: {price_str}")
        lines.append(
            f"Prob 1d: {ctx.p_up_1d:.0%} | 5d: {ctx.p_up_5d:.0%} | "
            f"E[ret 5d]: {ctx.expected_return_5d:+.2%}"
        )
        if ctx.shap_top5:
            top_drivers = ", ".join(
                f"{d.feature}({d.shap_value:+.2f})" for d in ctx.shap_top5[:3]
            )
            lines.append(f"SHAP: {top_drivers}")

    if rec.override_note:
        lines.append(f"🛡️ Guardrail: {rec.override_note}")
    if rec.model_news_divergence:
        note = rec.divergence_note or "Model prediction diverges from news sentiment."
        lines.append(f"⚡ Divergence: {note}")
    lines.append(f"Rationale: {rec.rationale}")

    return {"name": field_name, "value": "\n".join(lines), "inline": False}


def _format_watchlist_field(
    rec: WatchlistRecommendation,
    ctx: SymbolAdvisoryContext | None,
) -> dict[str, Any]:
    badges: list[str] = [rec.action.value]
    if rec.model_news_divergence:
        badges.append("⚡ DIVERGENCE")
    name_prefix = f"{rec.symbol}"
    if ctx is not None and ctx.name and ctx.name != ctx.symbol:
        name_prefix = f"{rec.symbol} ({ctx.name})"
    field_name = f"{name_prefix} | {' · '.join(badges)}"

    lines: list[str] = [f"Signal: **{rec.action.value}** (Conf: {rec.confidence:.0%})"]
    if ctx is not None:
        price_str = (
            f"{ctx.intraday_snapshot.price_1h}"
            if ctx.intraday_snapshot is not None
            else "N/A"
        )
        lines.append(
            f"1h Price: {price_str} | Prob 1d: {ctx.p_up_1d:.0%} | 5d: {ctx.p_up_5d:.0%}"
        )
    if rec.trigger_condition:
        lines.append(f"Trigger: {rec.trigger_condition}")
    lines.append(f"Rationale: {rec.rationale}")

    return {"name": field_name, "value": "\n".join(lines), "inline": False}


def _build_drift_embed(drift_report: DriftReport) -> dict[str, Any]:
    fields: list[dict[str, Any]] = []
    if drift_report.drift_detected:
        banner = drift_report.recommendation_banner or DRIFT_WARNING_BANNER
        fields.append(
            {
                "name": "🚨 Drift Alert",
                "value": banner,
                "inline": False,
            }
        )
    hit_1d = f"{drift_report.hit_rate_1d:.1%}" if drift_report.hit_rate_1d is not None else "N/A"
    hit_5d = f"{drift_report.hit_rate_5d:.1%}" if drift_report.hit_rate_5d is not None else "N/A"
    brier_1d = (
        f"{drift_report.brier_score_1d:.4f}"
        if drift_report.brier_score_1d is not None
        else "N/A"
    )
    brier_5d = (
        f"{drift_report.brier_score_5d:.4f}"
        if drift_report.brier_score_5d is not None
        else "N/A"
    )
    ic_5d = f"{drift_report.ic_5d:.4f}" if drift_report.ic_5d is not None else "N/A"

    fields.append(
        {
            "name": f"Rolling {drift_report.window_trading_days}d Metrics",
            "value": (
                f"Samples (1d/5d): {drift_report.sample_count_1d}/{drift_report.sample_count_5d}\n"
                f"Hit Rate (1d/5d): {hit_1d} / {hit_5d}\n"
                f"Brier (1d/5d): {brier_1d} / {brier_5d}\n"
                f"Spearman IC (5d): {ic_5d}"
            ),
            "inline": False,
        }
    )
    if drift_report.breach_reasons:
        fields.append(
            {
                "name": "Breach Reasons",
                "value": "\n".join(f"• {r}" for r in drift_report.breach_reasons),
                "inline": False,
            }
        )
    elif drift_report.insufficient_data:
        fields.append(
            {
                "name": "Status",
                "value": "Insufficient settled samples for drift evaluation.",
                "inline": False,
            }
        )

    title = (
        f"📉 Friday Model Drift Report ({drift_report.market.value} "
        f"{drift_report.as_of_date.isoformat()})"
    )
    return _sanitize_embed(
        {
            "title": title,
            "color": COLOR_DRIFT_ALERT if drift_report.drift_detected else COLOR_DRIFT_OK,
            "fields": fields,
        }
    )


def build_advisory_payloads(
    report: AdvisoryReport,
    contexts: Sequence[SymbolAdvisoryContext] | None = None,
    drift_report: DriftReport | None = None,
) -> list[dict[str, Any]]:
    """Build chunked Discord webhook payloads obeying all Discord Embed API limits."""
    ctx_map: dict[str, SymbolAdvisoryContext] = {}
    if contexts:
        for ctx in contexts:
            ctx_map[normalize_symbol(ctx.symbol)] = ctx

    embeds: list[dict[str, Any]] = _build_overview_embeds(report)

    if report.holding_recommendations:
        holding_fields = [
            _format_holding_field(rec, ctx_map.get(normalize_symbol(rec.symbol)))
            for rec in report.holding_recommendations
        ]
        embeds.extend(
            _split_fields_into_embeds(
                base_title=f"💼 Active Holdings ({report.market.value})",
                color=COLOR_HOLDINGS,
                fields=holding_fields,
            )
        )

    if report.watchlist_recommendations:
        watchlist_fields = [
            _format_watchlist_field(rec, ctx_map.get(normalize_symbol(rec.symbol)))
            for rec in report.watchlist_recommendations
        ]
        embeds.extend(
            _split_fields_into_embeds(
                base_title=f"🔭 Watchlist Signals ({report.market.value})",
                color=COLOR_WATCHLIST,
                fields=watchlist_fields,
            )
        )

    if drift_report is not None:
        embeds.append(_build_drift_embed(drift_report))

    return _pack_embeds_into_payloads(embeds)


def format_dry_run_summary(
    report: AdvisoryReport,
    drift_report: DriftReport | None = None,
) -> str:
    """Format a concise human-readable terminal summary for --dry-run."""
    lines: list[str] = [
        f"=== StockPulse {report.market.value} Advisory ({report.trade_date.isoformat()}) ===",
        f"Model: {report.model_version}",
        f"Overview: {report.market_overview}",
    ]
    if report.news_degraded:
        lines.append("[!] News Grounding Degraded: Stage 1 search fallback active.")
    if report.risk_warnings:
        lines.append("Risk Warnings:")
        lines.extend(f"  - {w}" for w in report.risk_warnings)

    if report.holding_recommendations:
        lines.append("Holdings:")
        for rec in report.holding_recommendations:
            override = f" [OVERRIDE: {rec.override_note}]" if rec.override_note else ""
            lines.append(
                f"  - {rec.symbol}: {rec.action.value} "
                f"(conf={rec.confidence:.0%}) - {rec.rationale}{override}"
            )

    if report.watchlist_recommendations:
        lines.append("Watchlist:")
        for rec in report.watchlist_recommendations:
            trig = f" | Trigger: {rec.trigger_condition}" if rec.trigger_condition else ""
            lines.append(
                f"  - {rec.symbol}: {rec.action.value} "
                f"(conf={rec.confidence:.0%}) - {rec.rationale}{trig}"
            )

    if drift_report is not None:
        hit_5d = (
            f"{drift_report.hit_rate_5d:.1%}" if drift_report.hit_rate_5d is not None else "N/A"
        )
        lines.append(
            f"Drift ({drift_report.window_trading_days}d): "
            f"hit_5d={hit_5d}, drift_detected={drift_report.drift_detected}"
        )
        if drift_report.drift_detected:
            lines.append(f"  {drift_report.recommendation_banner or DRIFT_WARNING_BANNER}")

    return "\n".join(lines)


class DiscordNotifier:
    """Dispatches chunked Discord Webhook Rich Embeds with retry on 429/5xx."""

    def __init__(
        self,
        webhook_url: str = "",
        http_client: httpx.Client | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self.http_client = http_client
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def render_payloads(
        self,
        report: AdvisoryReport,
        contexts: Sequence[SymbolAdvisoryContext] | None = None,
        drift_report: DriftReport | None = None,
    ) -> list[dict[str, Any]]:
        """Render Discord webhook payloads offline without sending HTTP requests."""
        return build_advisory_payloads(report, contexts=contexts, drift_report=drift_report)

    def _validate_webhook_url(self) -> None:
        if not self.webhook_url or not self.webhook_url.startswith("https://"):
            raise ValueError(
                "Discord webhook URL must be a non-empty URL starting with 'https://'."
            )

    def _retry_delay(self, response: httpx.Response | None, attempt: int) -> float:
        if response is not None and response.status_code == 429:
            raw_retry_after = response.headers.get("Retry-After")
            if raw_retry_after is not None:
                try:
                    parsed = float(raw_retry_after)
                    if parsed >= 0:
                        return parsed
                except ValueError:
                    pass
        return self.backoff_seconds * (2**attempt)

    def _post_payload(self, client: httpx.Client, payload: dict[str, Any]) -> None:
        for attempt in range(self.max_retries + 1):
            try:
                response = client.post(self.webhook_url, json=payload)
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise
                delay = self._retry_delay(None, attempt)
                logger.warning(
                    "Discord webhook transport error (%s); retrying in %.2fs",
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue

            if response.status_code == 429 or 500 <= response.status_code < 600:
                if attempt >= self.max_retries:
                    response.raise_for_status()
                delay = self._retry_delay(response, attempt)
                logger.warning(
                    "Discord webhook HTTP %d; retrying in %.2fs",
                    response.status_code,
                    delay,
                )
                time.sleep(delay)
                continue

            response.raise_for_status()
            return

    def send_advisory(
        self,
        report: AdvisoryReport,
        contexts: Sequence[SymbolAdvisoryContext] | None = None,
        drift_report: DriftReport | None = None,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        """Render and optionally post Discord Rich Embed payloads sequentially."""
        payloads = self.render_payloads(report, contexts=contexts, drift_report=drift_report)
        if dry_run:
            return payloads

        self._validate_webhook_url()
        if self.http_client is not None:
            for payload in payloads:
                self._post_payload(self.http_client, payload)
        else:
            with httpx.Client(timeout=15.0) as client:
                for payload in payloads:
                    self._post_payload(client, payload)
        return payloads

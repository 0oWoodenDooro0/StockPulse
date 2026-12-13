from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal

import httpx
import pytest

from stockpulse.config import Market
from stockpulse.journal.models import DriftReport
from stockpulse.llm.schemas import (
    AdvisoryReport,
    HoldingAction,
    HoldingRecommendation,
    ShapDriver,
    SymbolAdvisoryContext,
    WatchlistAction,
    WatchlistRecommendation,
)
from stockpulse.market.models import IntradaySnapshot
from stockpulse.notify import (
    MAX_DESCRIPTION_LEN,
    MAX_EMBEDS_PER_MESSAGE,
    MAX_FIELD_NAME_LEN,
    MAX_FIELD_VALUE_LEN,
    MAX_FIELDS_PER_EMBED,
    MAX_TITLE_LEN,
    MAX_TOTAL_CHARS_PER_MESSAGE,
    DiscordNotifier,
    build_advisory_payloads,
    format_dry_run_summary,
)
from stockpulse.risk.engine import PositionRiskAssessment, RiskFlag


def _base_report(**overrides: object) -> AdvisoryReport:
    defaults: dict[str, object] = {
        "market": Market.TW,
        "trade_date": date(2026, 12, 11),
        "model_version": "tw-v1.0.0",
        "market_overview": "Semiconductors led early gains after strong export orders.",
        "risk_warnings": ["Elevated US CPI volatility ahead of close."],
        "holding_recommendations": [],
        "watchlist_recommendations": [],
        "guardrail_overrides": [],
        "news_degraded": False,
    }
    defaults.update(overrides)
    return AdvisoryReport(**defaults)


def test_discord_limit_constants() -> None:
    assert MAX_EMBEDS_PER_MESSAGE == 10
    assert MAX_TOTAL_CHARS_PER_MESSAGE == 6000
    assert MAX_FIELDS_PER_EMBED == 25
    assert MAX_FIELD_NAME_LEN == 256
    assert MAX_FIELD_VALUE_LEN == 1024
    assert MAX_TITLE_LEN == 256
    assert MAX_DESCRIPTION_LEN == 4096


def test_build_advisory_payloads_market_overview_and_degraded_news() -> None:
    report = _base_report(news_degraded=True)
    payloads = build_advisory_payloads(report)

    assert len(payloads) == 1
    embeds = payloads[0]["embeds"]
    assert len(embeds) >= 1
    overview_embed = embeds[0]
    assert "TW" in overview_embed["title"]
    assert "2026-12-11" in overview_embed["title"]
    assert "Semiconductors led early gains" in overview_embed["description"]
    serialized = str(overview_embed)
    assert "tw-v1.0.0" in serialized
    assert "Elevated US CPI volatility" in serialized
    assert "degraded" in serialized.lower() or "降級" in serialized


def _make_context(
    symbol: str,
    *,
    market: Market = Market.TW,
    price_1h: Decimal = Decimal("1050"),
    pnl_pct: Decimal = Decimal("-0.095"),
    flags: list[RiskFlag] | None = None,
    p_up_1d: float = 0.62,
    p_up_5d: float = 0.71,
) -> SymbolAdvisoryContext:
    snapshot = IntradaySnapshot(
        market=market,
        symbol=symbol,
        as_of=datetime(2026, 12, 11, 2, 0, tzinfo=UTC),
        prev_close=Decimal("1040"),
        open_price=Decimal("1045"),
        price_1h=price_1h,
        high_1h=Decimal("1055"),
        low_1h=Decimal("1042"),
        volume_1h=12_500_000,
        gap_from_prev_close_pct=Decimal("0.0048"),
        change_from_open_pct=Decimal("0.0048"),
        source="fugle",
    )
    risk_flags = flags if flags is not None else []
    assessment = PositionRiskAssessment(
        market=market,
        symbol=symbol,
        currency="TWD" if market is Market.TW else "USD",
        shares=Decimal("1000"),
        avg_cost=Decimal("1160"),
        current_price=price_1h,
        market_value=price_1h * Decimal("1000"),
        total_cost=Decimal("1160000"),
        unrealized_pnl=(price_1h - Decimal("1160")) * Decimal("1000"),
        unrealized_pnl_pct=pnl_pct,
        position_weight=Decimal("0.32"),
        peak_price=Decimal("1200"),
        drawdown_from_peak_pct=Decimal("-0.125"),
        distance_to_stop_loss_pct=Decimal("-0.015"),
        flags=risk_flags,
        forbid_add=(
            RiskFlag.STOP_LOSS_BREACHED in risk_flags or RiskFlag.OVERWEIGHT in risk_flags
        ),
    )
    return SymbolAdvisoryContext(
        market=market,
        symbol=symbol,
        name="TSMC" if symbol == "2330" else symbol,
        intraday_snapshot=snapshot,
        p_up_1d=p_up_1d,
        p_up_5d=p_up_5d,
        expected_return_5d=0.034,
        uncertainty=0.12,
        shap_top5=[
            ShapDriver(feature="ret_5d", value=0.03, shap_value=0.18, direction="up"),
            ShapDriver(feature="rsi_14", value=64.0, shap_value=0.09, direction="up"),
        ],
        risk_assessment=assessment,
    )


def test_build_advisory_payloads_holdings_watchlist_and_drift_banner() -> None:
    report = _base_report(
        holding_recommendations=[
            HoldingRecommendation(
                symbol="2330",
                action=HoldingAction.STOP_LOSS,
                confidence=0.88,
                rationale="Stop-loss breached while news sentiment turned cautious.",
                model_news_divergence=True,
                divergence_note="Model bullish 5d vs negative macro headline.",
                override_note=(
                    "Overridden by deterministic risk guardrail: "
                    "STOP_LOSS_BREACHED forbids ADD."
                ),
            )
        ],
        watchlist_recommendations=[
            WatchlistRecommendation(
                symbol="2454",
                action=WatchlistAction.BUY_WATCH,
                confidence=0.74,
                rationale="Strong 1h relative volume breakout.",
                trigger_condition="Hold above 1380 on 15m close.",
            )
        ],
    )
    contexts = [
        _make_context(
            "2330",
            flags=[RiskFlag.STOP_LOSS_BREACHED, RiskFlag.OVERWEIGHT],
            p_up_1d=0.61,
            p_up_5d=0.68,
        ),
        _make_context("2454", price_1h=Decimal("1395"), p_up_1d=0.67, p_up_5d=0.75),
    ]
    drift = DriftReport(
        market=Market.TW,
        as_of_date=date(2026, 12, 11),
        window_trading_days=20,
        sample_count_1d=40,
        sample_count_5d=35,
        hit_rate_1d=0.45,
        hit_rate_5d=0.42,
        brier_score_1d=0.26,
        brier_score_5d=0.29,
        ic_5d=-0.03,
        insufficient_data=False,
        drift_detected=True,
        breach_reasons=["5d hit rate 0.42 < 0.50", "5d Brier 0.29 > 0.25"],
    )

    payloads = build_advisory_payloads(report, contexts=contexts, drift_report=drift)
    full_text = str(payloads)

    # Holding details
    assert "2330" in full_text
    assert "1050" in full_text
    assert "-9.50%" in full_text
    assert "STOP_LOSS_BREACHED" in full_text
    assert "OVERWEIGHT" in full_text
    assert "STOP_LOSS" in full_text
    assert "61%" in full_text
    assert "68%" in full_text
    assert "ret_5d" in full_text
    assert "Overridden by deterministic risk guardrail" in full_text
    assert "Model bullish 5d vs negative macro headline." in full_text

    # Watchlist details
    assert "2454" in full_text
    assert "BUY_WATCH" in full_text
    assert "Hold above 1380 on 15m close." in full_text

    # Friday drift warning banner
    assert "⚠️ 模型準確率出現漂移，建議執行 stockcli train 透過 Colab 重訓" in full_text
    assert "42.0%" in full_text or "0.42" in full_text
    assert "0.29" in full_text
    assert "-0.03" in full_text


def _assert_discord_limits(payloads: list[dict[str, object]]) -> None:
    assert len(payloads) >= 1
    for payload in payloads:
        embeds = payload["embeds"]
        assert isinstance(embeds, list)
        assert 1 <= len(embeds) <= MAX_EMBEDS_PER_MESSAGE
        total_chars = 0
        for embed in embeds:
            assert len(embed.get("title", "")) <= MAX_TITLE_LEN
            assert len(embed.get("description", "")) <= MAX_DESCRIPTION_LEN
            fields = embed.get("fields", [])
            assert len(fields) <= MAX_FIELDS_PER_EMBED
            embed_chars = len(embed.get("title", "")) + len(embed.get("description", ""))
            if "footer" in embed:
                embed_chars += len(embed["footer"].get("text", ""))
            for field in fields:
                assert len(field["name"]) <= MAX_FIELD_NAME_LEN
                assert len(field["value"]) <= MAX_FIELD_VALUE_LEN
                embed_chars += len(field["name"]) + len(field["value"])
            total_chars += embed_chars
        assert total_chars <= MAX_TOTAL_CHARS_PER_MESSAGE


def test_chunking_30_watchlist_symbols_and_oversized_rationale_preserves_all_symbols() -> None:
    huge_rationale = "R" * 1600
    huge_title_overview = "M" * 4500
    watchlist = [
        WatchlistRecommendation(
            symbol=f"SYM{i:02d}",
            action=WatchlistAction.BUY_WATCH if i % 2 == 0 else WatchlistAction.WAIT,
            confidence=0.65,
            rationale=huge_rationale,
            trigger_condition=f"Break above {100 + i}",
        )
        for i in range(30)
    ]
    report = _base_report(
        market_overview=huge_title_overview,
        watchlist_recommendations=watchlist,
    )

    payloads = build_advisory_payloads(report)
    _assert_discord_limits(payloads)

    # Because 30 items each have ~1024-char field value, must split across multiple payloads
    assert len(payloads) >= 2

    # Every single symbol must be present (no silent drops)
    combined = str(payloads)
    for i in range(30):
        assert f"SYM{i:02d}" in combined


def test_format_dry_run_summary_includes_key_sections() -> None:
    report = _base_report(
        holding_recommendations=[
            HoldingRecommendation(
                symbol="2330",
                action=HoldingAction.HOLD,
                confidence=0.80,
                rationale="Trend intact.",
            )
        ],
        watchlist_recommendations=[
            WatchlistRecommendation(
                symbol="2454",
                action=WatchlistAction.BUY_WATCH,
                confidence=0.72,
                rationale="Breakout setup.",
                trigger_condition="Above 1380",
            )
        ],
    )
    drift = DriftReport(
        market=Market.TW,
        as_of_date=date(2026, 12, 11),
        window_trading_days=20,
        sample_count_1d=20,
        sample_count_5d=20,
        hit_rate_5d=0.40,
        insufficient_data=False,
        drift_detected=True,
        breach_reasons=["5d hit rate 0.40 < 0.50"],
    )
    summary = format_dry_run_summary(report, drift_report=drift)
    assert "TW" in summary
    assert "2026-12-11" in summary
    assert "2330" in summary
    assert "HOLD" in summary
    assert "2454" in summary
    assert "BUY_WATCH" in summary
    assert "模型準確率出現漂移" in summary


def test_discord_notifier_dry_run_makes_zero_http_calls_even_with_empty_url() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = DiscordNotifier(webhook_url="", http_client=client)
    payloads = notifier.send_advisory(_base_report(), dry_run=True)

    assert len(payloads) >= 1
    assert called is False


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "http://discord.com/api/webhooks/123/abc",
        "ftp://discord.com/api/webhooks/123/abc",
        "not-a-url",
    ],
)
def test_discord_notifier_rejects_invalid_webhook_url_on_live_send(bad_url: str) -> None:
    notifier = DiscordNotifier(webhook_url=bad_url)
    with pytest.raises(ValueError, match="https://"):
        notifier.send_advisory(_base_report(), dry_run=False)


def test_discord_notifier_retries_429_with_retry_after_and_5xx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleep_calls: list[float] = []
    monkeypatch.setattr("stockpulse.notify.discord.time.sleep", sleep_calls.append)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "1.25"})
        if attempts == 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/token",
        http_client=client,
        max_retries=3,
        backoff_seconds=0.5,
    )
    payloads = notifier.send_advisory(_base_report(), dry_run=False)

    assert len(payloads) == 1
    assert attempts == 3
    assert sleep_calls == [1.25, 1.0]


def test_discord_notifier_raises_after_exhausting_5xx_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("stockpulse.notify.discord.time.sleep", lambda _: None)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Bad Gateway")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/token",
        http_client=client,
        max_retries=2,
        backoff_seconds=0.1,
    )
    with pytest.raises(httpx.HTTPStatusError):
        notifier.send_advisory(_base_report(), dry_run=False)


def test_overview_max_description_plus_long_warnings_splits_cleanly() -> None:
    report = _base_report(
        market_overview="O" * 5000,
        news_degraded=True,
        risk_warnings=["W1: " + ("X" * 1200), "W2: " + ("Y" * 1200)],
    )
    payloads = build_advisory_payloads(report)
    _assert_discord_limits(payloads)
    combined = str(payloads)
    assert "News Grounding Degraded" in combined
    assert "W1:" in combined


def test_discord_notifier_posts_multiple_chunks_sequentially_and_no_retry_on_400() -> None:
    posted_payloads: list[bytes] = []

    def handler_ok(request: httpx.Request) -> httpx.Response:
        posted_payloads.append(request.content)
        return httpx.Response(204)

    watchlist = [
        WatchlistRecommendation(
            symbol=f"W{i:02d}",
            action=WatchlistAction.AVOID,
            confidence=0.6,
            rationale="Z" * 1000,
        )
        for i in range(15)
    ]
    report = _base_report(watchlist_recommendations=watchlist)
    notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/token",
        http_client=httpx.Client(transport=httpx.MockTransport(handler_ok)),
    )
    payloads = notifier.send_advisory(report, dry_run=False)
    assert len(payloads) >= 2
    assert len(posted_payloads) == len(payloads)

    attempts = 0

    def handler_400(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, text="Bad Request")

    notifier_400 = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/123/token",
        http_client=httpx.Client(transport=httpx.MockTransport(handler_400)),
        max_retries=3,
    )
    with pytest.raises(httpx.HTTPStatusError):
        notifier_400.send_advisory(_base_report(), dry_run=False)
    assert attempts == 1

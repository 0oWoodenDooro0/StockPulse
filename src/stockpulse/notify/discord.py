from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from stockpulse.engine.state_machine import SignalEvent, SignalEventType
from stockpulse.risk.engine import DailySessionRiskState, SizingDecision

if TYPE_CHECKING:
    from stockpulse.journal.store import JournalTradeRecord
    from stockpulse.runner import SymbolScanRow

logger = logging.getLogger(__name__)

_DISCORD_WEBHOOK_RE = re.compile(
    r"^(?P<prefix>/api(?:/v\d+)?/webhooks/[^/]+/)[^/]+(?P<suffix>/?)$"
)

_EVENT_META: dict[SignalEventType, tuple[str, int, str]] = {
    SignalEventType.OUT_OF_BALANCE: (
        "失衡方向確認 (OUT_OF_BALANCE)",
        0x3498DB,
        "5 分 K 收盤離開前日價值區且 CVD 同向，確立單邊方向偏誤。",
    ),
    SignalEventType.LVN_ALERT: (
        "回測低量區警報 (LVN_ALERT)",
        0xF39C12,
        "價格回測脈衝區間內之低量區 (LVN)，等待吸收與大單確認。",
    ),
    SignalEventType.ENTRY_TRIGGER: (
        "進場訊號觸發 (ENTRY_TRIGGER)",
        0x2ECC71,
        "1 分 K 出現吸收、統計異常大單與實體確認 K，符合三步驟條件。",
    ),
    SignalEventType.MOVE_TO_BE: (
        "移動至含成本保本 (MOVE_TO_BE)",
        0x1ABC9C,
        "突破回測極值，停損上移至含手續費與 0.15% 當沖稅之保本價。",
    ),
    SignalEventType.TAKE_PROFIT_POC: (
        "觸及 POC 停利 (TAKE_PROFIT_POC)",
        0x27AE60,
        "價格觸及前方未碰觸之前日平衡區控制點 (POC)，執行停利出場。",
    ),
    SignalEventType.TRAILING_STOP: (
        "趨勢延伸移動停利 (TRAILING_STOP)",
        0x16A085,
        "趨勢延伸日觸及結構性移動停損價位，完成出場。",
    ),
    SignalEventType.STOP_LOSS: (
        "觸發停損出場 (STOP_LOSS)",
        0xE74C3C,
        "價格觸及單筆風險停損價位，嚴格執行停損保護本金。",
    ),
    SignalEventType.EOD_FLATTEN: (
        "收盤前強制平倉 (EOD_FLATTEN)",
        0x9B59B6,
        "進入 13:15 Asia/Taipei 強制平倉窗口，禁止留倉過夜。",
    ),
    SignalEventType.STOP_BREACHED_T0_LOCKED: (
        "當日觸及停損鎖倉 (STOP_BREACHED_T0_LOCKED)",
        0xE67E22,
        "受台股 T+1 賣出限制，當日買進部位無法同日平倉，已排定次一交易日開盤優先出場。",
    ),
    SignalEventType.BALANCE_RETURN_EXIT: (
        "重回平衡區出場 (BALANCE_RETURN_EXIT)",
        0x8E44AD,
        "60 分 K 收盤跌回前週價值區內（重回 Balance），依結構規則平倉出場。",
    ),
    SignalEventType.PORTFOLIO_DRAWDOWN_HALT: (
        "波段回撤熔斷停機 (PORTFOLIO_DRAWDOWN_HALT)",
        0xC0392B,
        "組合權益自高水位回撤達停機門檻，暫停所有新倉進場並持續保護既有持倉。",
    ),
}


def redact_webhook_url(url: str) -> str:
    """Mask Discord webhook tokens and query strings so secrets never enter logs."""
    cleaned = url.strip()
    if not cleaned:
        return ""
    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return "***"

    match = _DISCORD_WEBHOOK_RE.match(parts.path)
    if match:
        safe_path = f"{match.group('prefix')}***{match.group('suffix')}"
    else:
        segments = [seg for seg in parts.path.split("/") if seg]
        safe_path = f"/{segments[0]}/***" if len(segments) >= 2 else parts.path

    netloc = parts.hostname or parts.netloc
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, safe_path, "", ""))


def _side_label(side: Any) -> str:
    if side is None:
        return "無"
    raw = side.value if hasattr(side, "value") else str(side)
    if raw == "LONG":
        return "做多 (LONG)"
    if raw == "SHORT":
        return "做空 (SHORT)"
    return raw


class DiscordNotifier:
    """Discord Rich Embed webhook notifier with token redaction and degraded-safe sends."""

    def __init__(
        self,
        webhook_url: str = "",
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self._transport = transport
        self._timeout = timeout

    def format_signal_embed(
        self,
        event: SignalEvent,
        *,
        sizing: SizingDecision | None = None,
        risk_state: DailySessionRiskState | None = None,
    ) -> dict[str, Any]:
        """Format a Traditional Chinese Rich Embed for any ``SignalEventType``."""
        label, color, description = _EVENT_META[event.event_type]
        fields: list[dict[str, Any]] = [
            {"name": "方向", "value": _side_label(event.side), "inline": True},
            {"name": "價位", "value": f"{event.price} TWD", "inline": True},
            {"name": "Orderflow 模式", "value": event.orderflow_mode.value, "inline": True},
            {"name": "CVD", "value": str(event.cvd), "inline": True},
        ]

        if event.lvn_price is not None:
            fields.append({"name": "LVN 價位", "value": f"{event.lvn_price} TWD", "inline": True})
        if event.stop_price is not None:
            fields.append({"name": "停損價位", "value": f"{event.stop_price} TWD", "inline": True})
        if event.target_poc is not None:
            fields.append({"name": "目標 POC", "value": f"{event.target_poc} TWD", "inline": True})
        if event.retest_extreme is not None:
            fields.append(
                {"name": "回測極值", "value": f"{event.retest_extreme} TWD", "inline": True}
            )
        if event.is_trend_extension:
            fields.append({"name": "盤勢狀態", "value": "趨勢延伸日 (Trailing)", "inline": True})

        if sizing is not None:
            status = "核准" if sizing.approved else f"拒絕 ({sizing.reject_reason or 'UNKNOWN'})"
            fields.append({"name": "風控審核", "value": status, "inline": True})
            if sizing.approved:
                fields.append(
                    {
                        "name": "建議股數",
                        "value": f"{sizing.shares} 股 ({sizing.lots} 張)",
                        "inline": True,
                    }
                )
                fields.append(
                    {
                        "name": "預估最大虧損",
                        "value": f"{sizing.estimated_max_loss} TWD",
                        "inline": True,
                    }
                )
                if sizing.cost_adjusted_be is not None:
                    fields.append(
                        {
                            "name": "含成本保本價",
                            "value": f"{sizing.cost_adjusted_be} TWD",
                            "inline": True,
                        }
                    )
                if sizing.profit_rolling_active:
                    fields.append(
                        {"name": "利潤滾動", "value": "啟用 (House Money)", "inline": True}
                    )

        if risk_state is not None:
            fields.append(
                {
                    "name": "當日已實現損益",
                    "value": f"{risk_state.realized_pnl} TWD",
                    "inline": True,
                }
            )

        if event.reason:
            fields.append({"name": "觸發依據", "value": event.reason, "inline": False})

        return {
            "embeds": [
                {
                    "title": f"[{event.symbol}] {label}",
                    "description": description,
                    "color": color,
                    "timestamp": event.timestamp.isoformat(),
                    "fields": fields,
                    "footer": {"text": f"StockPulse XTAI • {event.orderflow_mode.value}"},
                }
            ]
        }

    def format_halt_embed(self, risk_state: DailySessionRiskState) -> dict[str, Any]:
        """Format a Traditional Chinese Rich Embed for ``DAILY_LOSS_HALT``."""
        loss_limit = risk_state.starting_equity * risk_state.daily_max_loss_pct
        fields = [
            {"name": "交易日期", "value": risk_state.trade_date.isoformat(), "inline": True},
            {"name": "當日起始資金", "value": f"{risk_state.starting_equity} TWD", "inline": True},
            {"name": "當日已實現損益", "value": f"{risk_state.realized_pnl} TWD", "inline": True},
            {"name": "當日最大虧損上限", "value": f"-{loss_limit} TWD", "inline": True},
            {"name": "已平倉筆數", "value": str(risk_state.trades_closed), "inline": True},
            {
                "name": "停機原因",
                "value": risk_state.halt_reason or "DAILY_LOSS_HALT",
                "inline": True,
            },
        ]
        return {
            "embeds": [
                {
                    "title": "[風控停機] DAILY_LOSS_HALT — 當日停止所有新進場",
                    "description": "當日已實現虧損觸及 2.0% 硬性上限，今日不再接受任何新進場訊號。",
                    "color": 0xC0392B,
                    "fields": fields,
                    "footer": {"text": "StockPulse XTAI • Deterministic Risk Guard"},
                }
            ]
        }

    def format_scan_embed(self, results: Sequence[SymbolScanRow]) -> dict[str, Any]:
        """Format a Traditional Chinese summary embed for ``stockcli scan`` results."""
        fields: list[dict[str, Any]] = []
        for row in results:
            title_parts = [row.symbol]
            if row.name:
                title_parts.append(row.name)
            if row.degraded_reason:
                value = f"狀態: DEGRADED ({row.degraded_reason})"
            else:
                lvns = ", ".join(str(p) for p in row.active_lvns) if row.active_lvns else "無"
                value = (
                    f"狀態: `{row.state}` | 現價: `{row.last_price}`\n"
                    f"前日 VA: `{row.prior_val}` / POC: `{row.prior_poc}` / `{row.prior_vah}`\n"
                    f"LVN: `{lvns}` | CVD: `{row.cvd}` | 模式: `{row.orderflow_mode.value}`"
                )
            fields.append({"name": " ".join(title_parts), "value": value, "inline": False})

        return {
            "embeds": [
                {
                    "title": f"StockPulse 盤中掃描摘要 ({len(results)} 檔)",
                    "description": "依據前日 70% 價值區與當日 Orderflow 狀態機彙整。",
                    "color": 0x2980B9,
                    "fields": fields[:25],
                    "footer": {"text": "StockPulse XTAI • Auction Market Scan"},
                }
            ]
        }

    def format_session_start_embed(
        self,
        session_date: date,
        rows: Sequence[SymbolScanRow],
        *,
        risk_state: DailySessionRiskState,
        resumed: bool = False,
    ) -> dict[str, Any]:
        """Format a Traditional Chinese Rich Embed for pre-market or mid-session startup."""
        active_count = sum(1 for row in rows if not row.degraded_reason)
        degraded_count = len(rows) - active_count
        title_prefix = "盤中恢復監控" if resumed else "盤前就緒"
        description = (
            "交易時段內重新接入 Fugle 即時成交串流。"
            if resumed
            else "今日台股交易日已完成前日價值區初始化，準備進入盤中監控。"
        )
        fields: list[dict[str, Any]] = [
            {"name": "交易日期", "value": session_date.isoformat(), "inline": True},
            {
                "name": "當日起始資金",
                "value": f"{risk_state.starting_equity} TWD",
                "inline": True,
            },
            {
                "name": "監控標的",
                "value": f"{active_count} 檔就緒 / {degraded_count} 檔降級",
                "inline": True,
            },
        ]
        for row in rows:
            label = f"{row.symbol} {row.name}".strip()
            if row.degraded_reason:
                value = f"DEGRADED ({row.degraded_reason})"
            else:
                dt_label = "可當沖" if row.can_day_trade else "不可當沖"
                value = (
                    f"前日 VAL: `{row.prior_val}` / POC: `{row.prior_poc}` / "
                    f"VAH: `{row.prior_vah}` | {dt_label} | 狀態: `{row.state}`"
                )
            fields.append({"name": label, "value": value, "inline": False})

        return {
            "embeds": [
                {
                    "title": f"[{title_prefix}] {session_date.isoformat()} 台股當沖監控啟動",
                    "description": description,
                    "color": 0x1F8B4C if degraded_count == 0 else 0xE67E22,
                    "fields": fields[:25],
                    "footer": {"text": "StockPulse XTAI • Trading-Day Supervisor"},
                }
            ]
        }

    def format_eod_summary_embed(
        self,
        session_date: date,
        *,
        risk_state: DailySessionRiskState,
        signal_counts: Mapping[str, int],
        trades: Sequence[JournalTradeRecord],
    ) -> dict[str, Any]:
        """Format a Traditional Chinese Rich Embed summarizing the completed trading day."""
        wins = sum(1 for t in trades if t.net_pnl > Decimal("0"))
        losses = sum(1 for t in trades if t.net_pnl < Decimal("0"))
        gross_pnl = sum((t.gross_pnl for t in trades), Decimal("0"))
        total_costs = sum((t.fees_and_tax for t in trades), Decimal("0"))
        trade_net_pnl = sum((t.net_pnl for t in trades), Decimal("0"))
        ending_equity = risk_state.starting_equity + risk_state.realized_pnl

        total_signals = sum(signal_counts.values())
        signal_summary = (
            " | ".join(f"`{k}`: {v}" for k, v in sorted(signal_counts.items()) if v > 0)
            if total_signals > 0
            else "今日無訊號觸發"
        )
        halt_status = (
            f"已停機 ({risk_state.halt_reason or 'DAILY_LOSS_HALT'})"
            if risk_state.halted
            else "正常"
        )
        color = (
            0xC0392B
            if risk_state.halted or risk_state.realized_pnl < Decimal("0")
            else 0x2ECC71 if risk_state.realized_pnl > Decimal("0") else 0x3498DB
        )
        fields: list[dict[str, Any]] = [
            {
                "name": "起始 / 結算資金",
                "value": f"{risk_state.starting_equity} → {ending_equity} TWD",
                "inline": True,
            },
            {"name": "當日已實現淨損益", "value": f"{risk_state.realized_pnl} TWD", "inline": True},
            {"name": "風控狀態", "value": halt_status, "inline": True},
            {
                "name": "平倉筆數 (勝 / 負)",
                "value": f"{len(trades)} 筆 ({wins} 勝 / {losses} 負)",
                "inline": True,
            },
            {"name": "毛損益 / 稅費", "value": f"{gross_pnl} / {total_costs} TWD", "inline": True},
            {"name": "紀錄淨損益", "value": f"{trade_net_pnl} TWD", "inline": True},
            {
                "name": f"盤中訊號統計 ({total_signals} 筆)",
                "value": signal_summary,
                "inline": False,
            },
        ]

        return {
            "embeds": [
                {
                    "title": f"[盤後摘要] {session_date.isoformat()} 台股當沖結算",
                    "description": "當日監控已於收盤後結束，系統將休眠至下一個台股交易日。",
                    "color": color,
                    "fields": fields[:25],
                    "footer": {"text": "StockPulse XTAI • End-of-Day Summary"},
                }
            ]
        }

    def format_system_alert_embed(
        self,
        title: str,
        message: str,
        *,
        level: str = "WARNING",
        fields: Sequence[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Format a Traditional Chinese Rich Embed for supervisor/stream system alerts."""
        norm_level = level.strip().upper()
        color = 0xE74C3C if norm_level in {"ERROR", "CRITICAL"} else 0xF39C12
        embed_fields = [
            {"name": name, "value": value, "inline": True} for name, value in (fields or [])
        ]
        return {
            "embeds": [
                {
                    "title": f"[系統告警 • {norm_level}] {title}",
                    "description": message,
                    "color": color,
                    "fields": embed_fields[:25],
                    "footer": {"text": "StockPulse XTAI • System Health Guard"},
                }
            ]
        }

    def send_payload(self, payload: dict[str, Any], *, dry_run: bool = False) -> bool:
        """Send webhook JSON safely without raising or leaking webhook secrets."""
        if dry_run:
            logger.info(
                "discord_send skipped=dry_run webhook=%s",
                redact_webhook_url(self.webhook_url) or "<unset>",
            )
            return False
        if not self.webhook_url:
            return False

        redacted = redact_webhook_url(self.webhook_url)
        try:
            with httpx.Client(transport=self._transport, timeout=self._timeout) as client:
                response = client.post(self.webhook_url, json=payload)
                response.raise_for_status()
            return True
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "status=DEGRADED notifier=discord cause=http_%s webhook=%s",
                exc.response.status_code,
                redacted,
            )
            return False
        except httpx.HTTPError as exc:
            logger.warning(
                "status=DEGRADED notifier=discord cause=%s webhook=%s",
                type(exc).__name__,
                redacted,
            )
            return False

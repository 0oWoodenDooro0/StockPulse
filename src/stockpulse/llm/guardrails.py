from __future__ import annotations

from collections.abc import Mapping, Sequence

from stockpulse.config import normalize_symbol
from stockpulse.llm.schemas import (
    AdvisoryReport,
    GuardrailOverrideRecord,
    HoldingAction,
    HoldingRecommendation,
)
from stockpulse.risk import PositionRiskAssessment, enforce_risk_guardrail


def _index_assessments(
    risk_assessments: Mapping[str, PositionRiskAssessment] | Sequence[PositionRiskAssessment],
) -> dict[str, PositionRiskAssessment]:
    if isinstance(risk_assessments, Mapping):
        return {normalize_symbol(k): v for k, v in risk_assessments.items()}
    return {normalize_symbol(item.symbol): item for item in risk_assessments}


def enforce_advisory_guardrails(
    report: AdvisoryReport,
    risk_assessments: Mapping[str, PositionRiskAssessment] | Sequence[PositionRiskAssessment],
) -> AdvisoryReport:
    """Deterministically enforce hard risk guardrails on every holding recommendation.

    Calls ``stockpulse.risk.enforce_risk_guardrail`` for each holding recommendation
    with a matching ``PositionRiskAssessment``, overriding ``ADD`` when
    ``STOP_LOSS_BREACHED`` or ``OVERWEIGHT`` is active and recording explicit
    ``override_note`` and ``guardrail_overrides`` entries.
    """
    assessments_by_symbol = _index_assessments(risk_assessments)
    updated_holdings: list[HoldingRecommendation] = []
    overrides: list[GuardrailOverrideRecord] = []

    for rec in report.holding_recommendations:
        norm_symbol = normalize_symbol(rec.symbol)
        assessment = assessments_by_symbol.get(norm_symbol)
        if assessment is None:
            updated_holdings.append(rec.model_copy(update={"symbol": norm_symbol}))
            continue

        enforced_str, reason = enforce_risk_guardrail(rec.action.value, assessment)
        enforced_action = HoldingAction(enforced_str)
        if reason is not None:
            overrides.append(
                GuardrailOverrideRecord(
                    symbol=norm_symbol,
                    original_action=rec.action,
                    enforced_action=enforced_action,
                    reason=reason,
                )
            )
            updated_holdings.append(
                rec.model_copy(
                    update={
                        "symbol": norm_symbol,
                        "action": enforced_action,
                        "override_note": reason,
                    }
                )
            )
        else:
            updated_holdings.append(
                rec.model_copy(
                    update={
                        "symbol": norm_symbol,
                        "override_note": None,
                    }
                )
            )

    return report.model_copy(
        update={
            "holding_recommendations": updated_holdings,
            "guardrail_overrides": overrides,
        }
    )

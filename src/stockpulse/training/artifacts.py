from __future__ import annotations

import math
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from stockpulse.config import Market
from stockpulse.storage.backend import StorageBackend

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "lgbm_1d.txt",
    "lgbm_5d.txt",
    "catboost_1d.cbm",
    "catboost_5d.cbm",
    "seq_model.onnx",
    "meta.pkl",
    "scaler.pkl",
    "feature_schema.json",
    "walkforward_report.json",
)


class ActiveVersionPointer(BaseModel):
    """Pointer to the currently promoted model bundle for a market."""

    market: Market
    version: str
    promoted_at: datetime
    metrics: dict[str, float] = Field(default_factory=dict)


class FoldMetrics(BaseModel):
    """Out-of-sample evaluation metrics for a single walk-forward fold."""

    fold_id: int
    n_train: int
    n_val: int
    ic_5d: float
    brier_1d: float
    brier_5d: float
    accuracy_1d: float
    accuracy_5d: float
    auc_5d: float


class WalkForwardReport(BaseModel):
    """Aggregated walk-forward CV report and promotion verdict."""

    market: Market
    version: str
    created_at: datetime
    n_folds: int
    n_samples: int
    oos_ic_5d: float
    oos_brier_1d: float
    oos_brier_5d: float
    oos_accuracy_1d: float
    oos_accuracy_5d: float
    oos_auc_5d: float
    fold_metrics: list[FoldMetrics] = Field(default_factory=list)
    promoted: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)


class PromotionThresholds(BaseModel):
    """Minimum out-of-sample thresholds required to promote a trained bundle."""

    min_oos_ic_5d: float = 0.02
    max_oos_brier_5d: float = 0.25
    min_oos_accuracy_5d: float = 0.51


def evaluate_promotion_gate(
    report: WalkForwardReport,
    thresholds: PromotionThresholds | None = None,
) -> tuple[bool, list[str]]:
    """Evaluate whether a walk-forward report passes promotion thresholds."""
    gate = thresholds or PromotionThresholds()
    reasons: list[str] = []

    if not math.isfinite(report.oos_ic_5d) or report.oos_ic_5d < gate.min_oos_ic_5d:
        reasons.append(
            f"oos_ic_5d ({report.oos_ic_5d:.4f}) < min_oos_ic_5d ({gate.min_oos_ic_5d:.4f})"
        )
    if not math.isfinite(report.oos_brier_5d) or report.oos_brier_5d > gate.max_oos_brier_5d:
        reasons.append(
            f"oos_brier_5d ({report.oos_brier_5d:.4f}) > "
            f"max_oos_brier_5d ({gate.max_oos_brier_5d:.4f})"
        )
    if (
        not math.isfinite(report.oos_accuracy_5d)
        or report.oos_accuracy_5d < gate.min_oos_accuracy_5d
    ):
        reasons.append(
            f"oos_accuracy_5d ({report.oos_accuracy_5d:.4f}) < "
            f"min_oos_accuracy_5d ({gate.min_oos_accuracy_5d:.4f})"
        )

    return (len(reasons) == 0, reasons)


class ArtifactStore:
    """Versioned model artifact persistence and promotion gate manager."""

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def artifact_prefix(self, market: Market, version: str) -> str:
        cleaned = version.strip().strip("/")
        if not cleaned:
            raise ValueError("version must be non-empty")
        return f"artifacts/{market.value.lower()}/{cleaned}"

    def active_version_key(self, market: Market) -> str:
        return f"artifacts/{market.value.lower()}/active_version.json"

    def save_bundle(self, market: Market, version: str, files: dict[str, bytes]) -> str:
        missing = [name for name in REQUIRED_ARTIFACT_FILES if name not in files]
        if missing:
            raise ValueError(f"Missing required artifact files: {', '.join(missing)}")

        prefix = self.artifact_prefix(market, version)
        for filename, content in files.items():
            self.storage.write_bytes(f"{prefix}/{filename}", content)
        return prefix

    def read_active_version(self, market: Market) -> ActiveVersionPointer | None:
        key = self.active_version_key(market)
        if not self.storage.exists(key):
            return None
        return ActiveVersionPointer.model_validate_json(self.storage.read_text(key))

    def promote_version(
        self,
        market: Market,
        version: str,
        report: WalkForwardReport,
        thresholds: PromotionThresholds | None = None,
    ) -> tuple[bool, list[str]]:
        passed, reasons = evaluate_promotion_gate(report, thresholds)
        if not passed:
            return False, reasons

        pointer = ActiveVersionPointer(
            market=market,
            version=version,
            promoted_at=datetime.now(UTC),
            metrics={
                "oos_ic_5d": report.oos_ic_5d,
                "oos_brier_1d": report.oos_brier_1d,
                "oos_brier_5d": report.oos_brier_5d,
                "oos_accuracy_1d": report.oos_accuracy_1d,
                "oos_accuracy_5d": report.oos_accuracy_5d,
                "oos_auc_5d": report.oos_auc_5d,
            },
        )
        self.storage.write_text(self.active_version_key(market), pointer.model_dump_json(indent=2))
        return True, []

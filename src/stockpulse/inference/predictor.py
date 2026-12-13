from __future__ import annotations

import json
import pickle
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import shap
from catboost import CatBoostClassifier
from pydantic import BaseModel, Field

from stockpulse.config import Market, normalize_symbol
from stockpulse.features import FeatureSchema, FoldScaler
from stockpulse.storage.backend import StorageBackend
from stockpulse.training.artifacts import REQUIRED_ARTIFACT_FILES, ArtifactStore


class FeatureAttribution(BaseModel):
    """Single SHAP feature driver returned by CPU inference."""

    feature: str
    value: float
    shap_value: float
    direction: Literal["positive", "negative", "neutral"]


class PredictionOutput(BaseModel):
    """Calibrated 1d/5d ensemble prediction and SHAP attribution for one symbol."""

    market: Market
    symbol: str
    model_version: str
    p_up_1d: float = Field(ge=0.0, le=1.0)
    p_up_5d: float = Field(ge=0.0, le=1.0)
    expected_return_5d: float
    uncertainty: float = Field(ge=0.0)
    branch_probs_1d: dict[str, float] = Field(default_factory=dict)
    branch_probs_5d: dict[str, float] = Field(default_factory=dict)
    shap_top5: list[FeatureAttribution] = Field(default_factory=list)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _load_catboost_model(raw: bytes) -> Any:
    """Load CatBoost native .cbm bytes, falling back to pickled constant classifier if needed."""
    with tempfile.NamedTemporaryFile(suffix=".cbm", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        model = CatBoostClassifier()
        try:
            model.load_model(tmp.name)
            return model
        except Exception:
            try:
                loaded = pickle.loads(raw)
            except Exception as exc:
                raise ValueError("Failed to load CatBoost artifact bytes") from exc
            if not hasattr(loaded, "predict_proba"):
                raise ValueError("Loaded fallback CatBoost artifact lacks predict_proba") from None
            return loaded


def _extract_positive_shap_matrix(raw_shap: Any, n_rows: int, n_features: int) -> np.ndarray:
    """Normalize SHAP TreeExplainer outputs across SHAP/LightGBM versions to (N, F)."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)

    if arr.ndim == 3:
        arr = arr[:, :, -1]
    elif arr.ndim == 1:
        arr = arr.reshape(n_rows, n_features)
    return arr


class EnsemblePredictor:
    """CPU-only inference engine combining LightGBM, CatBoost, ONNX Runtime, and TreeSHAP."""

    def __init__(
        self,
        *,
        market: Market,
        version: str,
        schema: FeatureSchema,
        scaler: FoldScaler,
        blender: Any,
        lgbm_1d: lgb.Booster,
        lgbm_5d: lgb.Booster,
        cat_1d: Any,
        cat_5d: Any,
        seq_session: ort.InferenceSession,
    ) -> None:
        self.market = market
        self.version = version
        self.schema = schema
        self.scaler = scaler
        self.blender = blender
        self._lgbm_1d = lgbm_1d
        self._lgbm_5d = lgbm_5d
        self._cat_1d = cat_1d
        self._cat_5d = cat_5d
        self._seq_session = seq_session
        self._shap_explainer = shap.TreeExplainer(self._lgbm_5d)

    @classmethod
    def load(
        cls,
        storage: StorageBackend,
        market: Market,
        version: str | None = None,
    ) -> EnsemblePredictor:
        """Load the active (or specified) versioned ensemble bundle from storage."""
        store = ArtifactStore(storage)
        resolved_version = version
        if resolved_version is None:
            pointer = store.read_active_version(market)
            if pointer is None:
                raise FileNotFoundError(
                    f"No active model version found for market {market.value}. "
                    "Run `stockcli train` to train and promote a bundle first."
                )
            resolved_version = pointer.version

        prefix = store.artifact_prefix(market, resolved_version)
        missing = [
            name for name in REQUIRED_ARTIFACT_FILES if not storage.exists(f"{prefix}/{name}")
        ]
        if missing:
            raise FileNotFoundError(
                f"Incomplete artifact bundle at {prefix!r}; missing files: {', '.join(missing)}"
            )

        schema_raw = json.loads(storage.read_text(f"{prefix}/feature_schema.json"))
        schema = FeatureSchema.model_validate(schema_raw)
        if schema.market is not market:
            raise ValueError(
                f"Artifact schema market mismatch: expected {market.value}, "
                f"got {schema.market.value}"
            )

        lgbm_1d = lgb.Booster(model_str=storage.read_text(f"{prefix}/lgbm_1d.txt"))
        lgbm_5d = lgb.Booster(model_str=storage.read_text(f"{prefix}/lgbm_5d.txt"))
        cat_1d = _load_catboost_model(storage.read_bytes(f"{prefix}/catboost_1d.cbm"))
        cat_5d = _load_catboost_model(storage.read_bytes(f"{prefix}/catboost_5d.cbm"))
        seq_session = ort.InferenceSession(
            storage.read_bytes(f"{prefix}/seq_model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        blender = pickle.loads(storage.read_bytes(f"{prefix}/meta.pkl"))
        scaler = pickle.loads(storage.read_bytes(f"{prefix}/scaler.pkl"))

        return cls(
            market=market,
            version=resolved_version,
            schema=schema,
            scaler=scaler,
            blender=blender,
            lgbm_1d=lgbm_1d,
            lgbm_5d=lgbm_5d,
            cat_1d=cat_1d,
            cat_5d=cat_5d,
            seq_session=seq_session,
        )

    def _predict_cat_proba(self, model: Any, x: np.ndarray) -> np.ndarray:
        probs = np.asarray(model.predict_proba(x), dtype=np.float64)
        return np.clip(probs[:, 1], 0.0, 1.0)

    def _predict_seq_proba(self, x_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(x_seq, dtype=np.float32)
        logits = self._seq_session.run(["logits"], {"sequence": arr})[0]
        probs = _sigmoid(np.asarray(logits, dtype=np.float64))
        return np.clip(probs[:, 0], 0.0, 1.0), np.clip(probs[:, 1], 0.0, 1.0)

    def predict_batch(
        self,
        symbols: Sequence[str],
        eod_features: pd.DataFrame,
        x_seq: np.ndarray,
        top_k_shap: int = 5,
    ) -> list[PredictionOutput]:
        """Run CPU batch inference across LightGBM, CatBoost, ONNX Runtime, and TreeSHAP."""
        n_rows = len(symbols)
        if n_rows == 0:
            return []
        if len(eod_features) != n_rows:
            raise ValueError(
                f"Row count mismatch: len(symbols)={n_rows} "
                f"!= len(eod_features)={len(eod_features)}"
            )

        missing_cols = [c for c in self.schema.eod_features if c not in eod_features.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required EOD feature columns: {', '.join(missing_cols)}"
            )

        expected_seq_tail = (self.schema.seq_len, len(self.schema.seq_features))
        seq_arr = np.asarray(x_seq, dtype=np.float32)
        if (
            seq_arr.ndim != 3
            or seq_arr.shape[0] != n_rows
            or seq_arr.shape[1:] != expected_seq_tail
        ):
            raise ValueError(
                f"Sequence tensor shape mismatch: expected {(n_rows, *expected_seq_tail)}, "
                f"got {seq_arr.shape}"
            )

        raw_tab = eod_features[self.schema.eod_features].to_numpy(dtype=np.float64, copy=True)
        clean_tab = np.nan_to_num(raw_tab, nan=0.0, posinf=0.0, neginf=0.0)
        clean_seq = np.nan_to_num(seq_arr, nan=0.0, posinf=0.0, neginf=0.0)
        x_tab_scaled = self.scaler.transform_tab(clean_tab)
        x_seq_scaled = self.scaler.transform_seq(clean_seq)

        lgbm_p1 = np.clip(
            np.asarray(self._lgbm_1d.predict(x_tab_scaled), dtype=np.float64), 0.0, 1.0
        )
        lgbm_p5 = np.clip(
            np.asarray(self._lgbm_5d.predict(x_tab_scaled), dtype=np.float64), 0.0, 1.0
        )
        cat_p1 = self._predict_cat_proba(self._cat_1d, x_tab_scaled)
        cat_p5 = self._predict_cat_proba(self._cat_5d, x_tab_scaled)
        seq_p1, seq_p5 = self._predict_seq_proba(x_seq_scaled)

        branch_1d = np.column_stack([lgbm_p1, cat_p1, seq_p1])
        branch_5d = np.column_stack([lgbm_p5, cat_p5, seq_p5])
        p_up_1d, p_up_5d, exp_ret_5d, uncertainty = self.blender.predict(branch_1d, branch_5d)

        raw_shap = self._shap_explainer.shap_values(x_tab_scaled)
        shap_matrix = _extract_positive_shap_matrix(
            raw_shap, n_rows=n_rows, n_features=len(self.schema.eod_features)
        )

        k = max(0, min(top_k_shap, len(self.schema.eod_features)))
        outputs: list[PredictionOutput] = []
        for i, sym in enumerate(symbols):
            row_shap = shap_matrix[i]
            top_indices = np.argsort(np.abs(row_shap))[::-1][:k]
            attributions: list[FeatureAttribution] = []
            for feat_idx in top_indices:
                sv = float(row_shap[feat_idx])
                raw_val = float(raw_tab[i, feat_idx]) if np.isfinite(raw_tab[i, feat_idx]) else 0.0
                direction: Literal["positive", "negative", "neutral"] = (
                    "positive" if sv > 0.0 else ("negative" if sv < 0.0 else "neutral")
                )
                attributions.append(
                    FeatureAttribution(
                        feature=self.schema.eod_features[int(feat_idx)],
                        value=raw_val,
                        shap_value=sv,
                        direction=direction,
                    )
                )

            outputs.append(
                PredictionOutput(
                    market=self.market,
                    symbol=normalize_symbol(sym),
                    model_version=self.version,
                    p_up_1d=float(np.clip(p_up_1d[i], 0.0, 1.0)),
                    p_up_5d=float(np.clip(p_up_5d[i], 0.0, 1.0)),
                    expected_return_5d=float(exp_ret_5d[i]),
                    uncertainty=float(max(0.0, uncertainty[i])),
                    branch_probs_1d={
                        "lgbm": float(lgbm_p1[i]),
                        "catboost": float(cat_p1[i]),
                        "seq": float(seq_p1[i]),
                    },
                    branch_probs_5d={
                        "lgbm": float(lgbm_p5[i]),
                        "catboost": float(cat_p5[i]),
                        "seq": float(seq_p5[i]),
                    },
                    shap_top5=attributions,
                )
            )
        return outputs

    def predict_one(
        self,
        symbol: str,
        eod_row: pd.Series | pd.DataFrame | Mapping[str, float],
        x_seq: np.ndarray,
        top_k_shap: int = 5,
    ) -> PredictionOutput:
        """Convenience wrapper for single-symbol inference."""
        if isinstance(eod_row, pd.DataFrame):
            if len(eod_row) != 1:
                raise ValueError(f"Expected single-row DataFrame, got {len(eod_row)} rows")
            df = eod_row
        elif isinstance(eod_row, pd.Series):
            df = eod_row.to_frame().T.reset_index(drop=True)
        else:
            df = pd.DataFrame([dict(eod_row)])

        seq_arr = np.asarray(x_seq, dtype=np.float32)
        if seq_arr.ndim == 2:
            seq_arr = seq_arr[np.newaxis, :, :]
        return self.predict_batch([symbol], df, seq_arr, top_k_shap=top_k_shap)[0]


def load_local_predictor(
    artifact_dir: Path, market: Market, version: str | None = None
) -> EnsemblePredictor:
    """Helper to load an EnsemblePredictor from a local workspace root."""
    from stockpulse.storage import LocalStorage

    return EnsemblePredictor.load(LocalStorage(artifact_dir), market=market, version=version)

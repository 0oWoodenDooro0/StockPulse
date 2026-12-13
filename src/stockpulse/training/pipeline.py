from __future__ import annotations

import json
import pickle
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from pydantic import BaseModel, Field
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score

from stockpulse.config import Market
from stockpulse.features import (
    EOD_BASE_FEATURES,
    SEQUENCE_FEATURES,
    TW_CHIP_FEATURES,
    US_MACRO_FEATURES,
    US_SECTOR_FEATURES,
    FeatureSchema,
    FoldScaler,
    WalkForwardSplitter,
    add_cross_sectional_ranks,
    build_eod_features,
    build_forward_labels,
    build_sequence_tensors,
    resolve_us_sector_etf,
)
from stockpulse.storage.backend import StorageBackend
from stockpulse.training.artifacts import (
    ArtifactStore,
    FoldMetrics,
    PromotionThresholds,
    WalkForwardReport,
    evaluate_promotion_gate,
)
from stockpulse.training.seq_model import predict_sequence_onnx, train_and_export_sequence_onnx


class TrainingConfig(BaseModel):
    """Hyperparameters and walk-forward CV settings for ensemble training."""

    n_splits: int = Field(default=5, ge=1)
    min_train_dates: int = Field(default=120, ge=10)
    val_dates: int = Field(default=20, ge=5)
    purge_gap: int = Field(default=5, ge=5)
    seq_len: int = Field(default=60, ge=1)
    scaler_type: Literal["robust", "standard"] = "robust"
    lgbm_n_estimators: int = Field(default=120, ge=1)
    lgbm_learning_rate: float = Field(default=0.05, gt=0.0)
    lgbm_max_depth: int = Field(default=4, ge=1)
    lgbm_num_leaves: int = Field(default=15, ge=2)
    lgbm_min_child_samples: int = Field(default=40, ge=5)
    lgbm_colsample_bytree: float = Field(default=0.7, gt=0.0, le=1.0)
    lgbm_subsample: float = Field(default=0.8, gt=0.0, le=1.0)
    lgbm_reg_lambda: float = Field(default=5.0, ge=0.0)
    catboost_iterations: int = Field(default=120, ge=1)
    catboost_depth: int = Field(default=4, ge=1, le=10)
    catboost_l2_leaf_reg: float = Field(default=10.0, ge=0.0)
    seq_epochs: int = Field(default=10, ge=1)
    target_mode: Literal["alpha", "absolute"] = "alpha"
    random_state: int = 42
    use_torch: bool | None = None


class _ConstantClassifier:
    """Fallback binary classifier when a training fold contains only one class."""

    def __init__(self, prob: float) -> None:
        self.prob = float(np.clip(prob, 1e-4, 1.0 - 1e-4))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        p1 = np.full(n, self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p1, p1])


class MetaBlender:
    """Calibrated meta-blender over [lgbm, catboost, seq] branch probabilities."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.clf_1d: Any = None
        self.clf_5d: Any = None
        self.ret_reg_5d: Ridge | None = None

    def _fit_clf(self, x: np.ndarray, y: np.ndarray) -> Any:
        y_int = (np.asarray(y) > 0.5).astype(np.int64)
        if len(np.unique(y_int)) < 2:
            return _ConstantClassifier(float(y_int.mean()) if len(y_int) else 0.5)
        base_clf = LogisticRegression(max_iter=500, random_state=self.random_state)
        min_class_count = int(np.bincount(y_int, minlength=2).min())
        if min_class_count >= 3:
            cv_folds = min(5, min_class_count)
            clf = CalibratedClassifierCV(base_clf, cv=cv_folds, method="sigmoid")
            clf.fit(x, y_int)
            return clf
        base_clf.fit(x, y_int)
        return base_clf

    def fit(
        self,
        branch_probs_1d: np.ndarray,
        branch_probs_5d: np.ndarray,
        y_1d: np.ndarray,
        y_5d: np.ndarray,
        ret_5d: np.ndarray,
    ) -> MetaBlender:
        x1 = np.asarray(branch_probs_1d, dtype=np.float64)
        x5 = np.asarray(branch_probs_5d, dtype=np.float64)
        self.clf_1d = self._fit_clf(x1, y_1d)
        self.clf_5d = self._fit_clf(x5, y_5d)
        self.ret_reg_5d = Ridge(alpha=1.0)
        self.ret_reg_5d.fit(x5, np.asarray(ret_5d, dtype=np.float64))
        return self

    def predict(
        self,
        branch_probs_1d: np.ndarray,
        branch_probs_5d: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(p_up_1d, p_up_5d, expected_return_5d, uncertainty)``."""
        if self.clf_1d is None or self.clf_5d is None or self.ret_reg_5d is None:
            raise RuntimeError("MetaBlender is not fitted yet.")
        x1 = np.atleast_2d(np.asarray(branch_probs_1d, dtype=np.float64))
        x5 = np.atleast_2d(np.asarray(branch_probs_5d, dtype=np.float64))
        p1 = self.clf_1d.predict_proba(x1)[:, 1]
        p5 = self.clf_5d.predict_proba(x5)[:, 1]
        exp_ret = self.ret_reg_5d.predict(x5)
        uncertainty = np.std(x5, axis=1)
        return p1, p5, exp_ret, uncertainty


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Outcome of a full ensemble training and promotion-gate run."""

    market: Market
    version: str
    report: WalkForwardReport
    promoted: bool
    rejection_reasons: list[str]
    artifact_prefix: str


def _safe_spearman_ic(preds: np.ndarray, actuals: np.ndarray) -> float:
    if len(preds) < 3 or np.std(preds) < 1e-12 or np.std(actuals) < 1e-12:
        return 0.0
    corr, _ = spearmanr(preds, actuals)
    return float(corr) if np.isfinite(corr) else 0.0


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_int = (np.asarray(y_true) > 0.5).astype(np.int64)
    if len(np.unique(y_int)) < 2:
        return 0.5
    return float(roc_auc_score(y_int, y_prob))


def _fit_lgbm(
    x: np.ndarray,
    y: np.ndarray,
    cfg: TrainingConfig,
) -> LGBMClassifier:
    # Clamp min_child_samples for tiny synthetic panels so splits remain feasible
    min_child_samples = min(cfg.lgbm_min_child_samples, max(5, len(x) // 5))
    params: dict[str, Any] = {
        "n_estimators": cfg.lgbm_n_estimators,
        "learning_rate": cfg.lgbm_learning_rate,
        "max_depth": cfg.lgbm_max_depth,
        "num_leaves": cfg.lgbm_num_leaves,
        "min_child_samples": min_child_samples,
        "colsample_bytree": cfg.lgbm_colsample_bytree,
        "subsample": cfg.lgbm_subsample,
        "reg_lambda": cfg.lgbm_reg_lambda,
        "random_state": cfg.random_state,
        "verbosity": -1,
        "n_jobs": 1,
    }
    if cfg.lgbm_subsample < 1.0:
        params["subsample_freq"] = 1
    model = LGBMClassifier(**params)
    model.fit(x, (y > 0.5).astype(np.int64))
    return model


def _fit_catboost(
    x: np.ndarray,
    y: np.ndarray,
    cfg: TrainingConfig,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=cfg.catboost_iterations,
        depth=cfg.catboost_depth,
        l2_leaf_reg=cfg.catboost_l2_leaf_reg,
        random_seed=cfg.random_state,
        verbose=0,
        allow_writing_files=False,
        thread_count=1,
    )
    y_int = (y > 0.5).astype(np.int64)
    if len(np.unique(y_int)) < 2:
        # CatBoost requires >=2 classes; flip a single dummy weight-0 or use constant wrapper
        return _ConstantClassifier(float(y_int.mean()) if len(y_int) else 0.5)  # type: ignore[return-value]
    model.fit(x, y_int)
    return model


class EnsembleTrainer:
    """Walk-forward CV ensemble trainer (LightGBM + CatBoost + ONNX Sequence + MetaBlender)."""

    def __init__(
        self,
        storage: StorageBackend,
        config: TrainingConfig | None = None,
        thresholds: PromotionThresholds | None = None,
    ) -> None:
        self.storage = storage
        self.config = config or TrainingConfig()
        self.thresholds = thresholds or PromotionThresholds()
        self.store = ArtifactStore(storage)

    def _assemble_dataset(
        self,
        market: Market,
        panel_by_symbol: dict[str, pd.DataFrame],
        benchmark_bars: pd.DataFrame,
        chips_by_symbol: dict[str, pd.DataFrame] | None = None,
        margin_by_symbol: dict[str, pd.DataFrame] | None = None,
        vix_bars: pd.DataFrame | None = None,
        tnx_bars: pd.DataFrame | None = None,
        sector_bars_by_etf: dict[str, pd.DataFrame] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
        base_cols = list(EOD_BASE_FEATURES)
        if market is Market.TW:
            base_cols.extend(TW_CHIP_FEATURES)
        if market is Market.US:
            base_cols.extend(US_MACRO_FEATURES)
            base_cols.extend(US_SECTOR_FEATURES)

        target_1d_col, target_5d_col, ret_5d_col = self._target_columns()

        frames: list[pd.DataFrame] = []
        seq_chunks: list[np.ndarray] = []

        for symbol in sorted(panel_by_symbol):
            bars = panel_by_symbol[symbol]
            if bars.empty:
                continue

            chips = chips_by_symbol.get(symbol) if chips_by_symbol else None
            margin = margin_by_symbol.get(symbol) if margin_by_symbol else None
            sector_etf = resolve_us_sector_etf(symbol) if market is Market.US else None
            sector_bars = (
                sector_bars_by_etf.get(sector_etf)
                if sector_bars_by_etf and sector_etf is not None
                else None
            )
            eod_df = build_eod_features(
                bars=bars,
                benchmark_bars=benchmark_bars,
                chips=chips,
                margin=margin,
                market=market,
                vix_bars=vix_bars,
                tnx_bars=tnx_bars,
                sector_bars=sector_bars,
            )
            labels_df = build_forward_labels(bars=bars, benchmark_bars=benchmark_bars)
            seq_dates, x_seq = build_sequence_tensors(
                bars=bars,
                seq_len=self.config.seq_len,
                benchmark_bars=benchmark_bars,
            )
            if len(seq_dates) == 0:
                continue

            merged = eod_df.merge(
                labels_df[["date", ret_5d_col, target_1d_col, target_5d_col]],
                on="date",
                how="inner",
            )
            seq_idx_map = {d: i for i, d in enumerate(seq_dates)}
            valid_mask = (
                merged["date"].isin(seq_idx_map)
                & merged[target_1d_col].notna()
                & merged[target_5d_col].notna()
                & merged[ret_5d_col].notna()
            )
            merged = merged.loc[valid_mask].copy()
            if merged.empty:
                continue

            merged["symbol"] = symbol
            seq_indices = [seq_idx_map[d] for d in merged["date"]]
            seq_chunks.append(x_seq[seq_indices])
            frames.append(merged)

        if not frames:
            raise ValueError("No valid training samples assembled from panel_by_symbol.")

        panel_df = pd.concat(frames, ignore_index=True)
        all_seq = np.concatenate(seq_chunks, axis=0)

        rank_targets = [
            c for c in ("ret_5d", "ret_20d", "vol_ratio_20d", "rsi_14") if c in panel_df
        ]
        panel_df = add_cross_sectional_ranks(panel_df, feature_cols=rank_targets)
        rank_cols = [f"{c}_rank" for c in rank_targets]
        eod_feature_cols = [*base_cols, *rank_cols]

        # Chronological sort for WalkForwardSplitter while keeping sequence tensor aligned
        panel_df["_orig_idx"] = np.arange(len(panel_df))
        panel_df = panel_df.sort_values(["date", "symbol"]).reset_index(drop=True)
        aligned_seq = all_seq[panel_df["_orig_idx"].to_numpy(dtype=np.int64)]
        panel_df = panel_df.drop(columns=["_orig_idx"], errors="ignore")

        return panel_df, aligned_seq, eod_feature_cols

    def _target_columns(self) -> tuple[str, str, str]:
        if self.config.target_mode == "alpha":
            return "target_alpha_1d", "target_alpha_5d", "alpha_5d_fwd"
        return "target_up_1d", "target_up_5d", "ret_5d_fwd"

    def train_from_panel(
        self,
        market: Market,
        panel_by_symbol: dict[str, pd.DataFrame],
        benchmark_bars: pd.DataFrame,
        chips_by_symbol: dict[str, pd.DataFrame] | None = None,
        margin_by_symbol: dict[str, pd.DataFrame] | None = None,
        vix_bars: pd.DataFrame | None = None,
        tnx_bars: pd.DataFrame | None = None,
        sector_bars_by_etf: dict[str, pd.DataFrame] | None = None,
        version: str | None = None,
    ) -> TrainingResult:
        """Run walk-forward CV, fit final production models, save bundle & evaluate gate."""
        run_version = version or datetime.now(UTC).strftime("v%Y%m%d%H%M%S")
        panel_df, x_seq_all, eod_feature_cols = self._assemble_dataset(
            market=market,
            panel_by_symbol=panel_by_symbol,
            benchmark_bars=benchmark_bars,
            chips_by_symbol=chips_by_symbol,
            margin_by_symbol=margin_by_symbol,
            vix_bars=vix_bars,
            tnx_bars=tnx_bars,
            sector_bars_by_etf=sector_bars_by_etf,
        )

        x_tab_all = np.nan_to_num(
            panel_df[eod_feature_cols].to_numpy(dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        target_1d_col, target_5d_col, ret_5d_col = self._target_columns()
        y_1d_all = panel_df[target_1d_col].to_numpy(dtype=np.float64)
        y_5d_all = panel_df[target_5d_col].to_numpy(dtype=np.float64)
        ret_5d_all = panel_df[ret_5d_col].to_numpy(dtype=np.float64)

        splitter = WalkForwardSplitter(
            n_splits=self.config.n_splits,
            min_train_dates=self.config.min_train_dates,
            val_dates=self.config.val_dates,
            purge_gap=self.config.purge_gap,
            expanding=True,
        )
        folds = splitter.split(panel_df["date"])

        oof_p1_list: list[np.ndarray] = []
        oof_p5_list: list[np.ndarray] = []
        oof_y1_list: list[np.ndarray] = []
        oof_y5_list: list[np.ndarray] = []
        oof_r5_list: list[np.ndarray] = []
        fold_metrics: list[FoldMetrics] = []

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)

            for fold in folds:
                tr_idx = fold.train_idx
                va_idx = fold.val_idx

                scaler = FoldScaler(scaler_type=self.config.scaler_type)
                scaler.fit(x_tab=x_tab_all[tr_idx], x_seq=x_seq_all[tr_idx])

                x_tab_tr = scaler.transform_tab(x_tab_all[tr_idx])
                x_tab_va = scaler.transform_tab(x_tab_all[va_idx])
                x_seq_tr = scaler.transform_seq(x_seq_all[tr_idx])
                x_seq_va = scaler.transform_seq(x_seq_all[va_idx])

                lgbm_1d = _fit_lgbm(x_tab_tr, y_1d_all[tr_idx], self.config)
                lgbm_5d = _fit_lgbm(x_tab_tr, y_5d_all[tr_idx], self.config)
                cat_1d = _fit_catboost(x_tab_tr, y_1d_all[tr_idx], self.config)
                cat_5d = _fit_catboost(x_tab_tr, y_5d_all[tr_idx], self.config)

                fold_onnx = tmp_dir / f"fold_{fold.fold_id}.onnx"
                train_and_export_sequence_onnx(
                    x_seq_tr,
                    y_1d_all[tr_idx],
                    y_5d_all[tr_idx],
                    fold_onnx,
                    epochs=self.config.seq_epochs,
                    random_state=self.config.random_state,
                    use_torch=self.config.use_torch,
                )
                seq_p1, seq_p5 = predict_sequence_onnx(fold_onnx, x_seq_va)

                lgbm_p1 = lgbm_1d.predict_proba(x_tab_va)[:, 1]
                lgbm_p5 = lgbm_5d.predict_proba(x_tab_va)[:, 1]
                cat_p1 = cat_1d.predict_proba(x_tab_va)[:, 1]
                cat_p5 = cat_5d.predict_proba(x_tab_va)[:, 1]

                fold_p1 = np.column_stack([lgbm_p1, cat_p1, seq_p1])
                fold_p5 = np.column_stack([lgbm_p5, cat_p5, seq_p5])
                mean_p1 = fold_p1.mean(axis=1)
                mean_p5 = fold_p5.mean(axis=1)

                y1_va = y_1d_all[va_idx]
                y5_va = y_5d_all[va_idx]
                r5_va = ret_5d_all[va_idx]

                fold_metrics.append(
                    FoldMetrics(
                        fold_id=fold.fold_id,
                        n_train=len(tr_idx),
                        n_val=len(va_idx),
                        ic_5d=_safe_spearman_ic(mean_p5, r5_va),
                        brier_1d=float(brier_score_loss((y1_va > 0.5).astype(int), mean_p1)),
                        brier_5d=float(brier_score_loss((y5_va > 0.5).astype(int), mean_p5)),
                        accuracy_1d=float(np.mean((mean_p1 >= 0.5) == (y1_va > 0.5))),
                        accuracy_5d=float(np.mean((mean_p5 >= 0.5) == (y5_va > 0.5))),
                        auc_5d=_safe_auc(y5_va, mean_p5),
                    )
                )

                oof_p1_list.append(fold_p1)
                oof_p5_list.append(fold_p5)
                oof_y1_list.append(y1_va)
                oof_y5_list.append(y5_va)
                oof_r5_list.append(r5_va)

            oof_p1 = np.vstack(oof_p1_list)
            oof_p5 = np.vstack(oof_p5_list)
            oof_y1 = np.concatenate(oof_y1_list)
            oof_y5 = np.concatenate(oof_y5_list)
            oof_r5 = np.concatenate(oof_r5_list)

            blender = MetaBlender(random_state=self.config.random_state).fit(
                oof_p1, oof_p5, oof_y1, oof_y5, oof_r5
            )
            oof_mean_p1 = oof_p1.mean(axis=1)
            oof_mean_p5 = oof_p5.mean(axis=1)

            created_at = datetime.now(UTC)
            report = WalkForwardReport(
                market=market,
                version=run_version,
                created_at=created_at,
                n_folds=len(folds),
                n_samples=len(oof_y5),
                oos_ic_5d=_safe_spearman_ic(oof_mean_p5, oof_r5),
                oos_brier_1d=float(brier_score_loss((oof_y1 > 0.5).astype(int), oof_mean_p1)),
                oos_brier_5d=float(brier_score_loss((oof_y5 > 0.5).astype(int), oof_mean_p5)),
                oos_accuracy_1d=float(np.mean((oof_mean_p1 >= 0.5) == (oof_y1 > 0.5))),
                oos_accuracy_5d=float(np.mean((oof_mean_p5 >= 0.5) == (oof_y5 > 0.5))),
                oos_auc_5d=_safe_auc(oof_y5, oof_mean_p5),
                fold_metrics=fold_metrics,
            )

            passed, reasons = evaluate_promotion_gate(report, self.thresholds)
            report.promoted = passed
            report.rejection_reasons = reasons

            # Fit final production models on full valid dataset
            final_scaler = FoldScaler(scaler_type=self.config.scaler_type)
            final_scaler.fit(x_tab=x_tab_all, x_seq=x_seq_all)
            x_tab_final = final_scaler.transform_tab(x_tab_all)
            x_seq_final = final_scaler.transform_seq(x_seq_all)

            final_lgbm_1d = _fit_lgbm(x_tab_final, y_1d_all, self.config)
            final_lgbm_5d = _fit_lgbm(x_tab_final, y_5d_all, self.config)
            final_cat_1d = _fit_catboost(x_tab_final, y_1d_all, self.config)
            final_cat_5d = _fit_catboost(x_tab_final, y_5d_all, self.config)

            final_dir = tmp_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            final_lgbm_1d.booster_.save_model(str(final_dir / "lgbm_1d.txt"))
            final_lgbm_5d.booster_.save_model(str(final_dir / "lgbm_5d.txt"))

            if isinstance(final_cat_1d, CatBoostClassifier):
                final_cat_1d.save_model(str(final_dir / "catboost_1d.cbm"))
            else:
                (final_dir / "catboost_1d.cbm").write_bytes(pickle.dumps(final_cat_1d))

            if isinstance(final_cat_5d, CatBoostClassifier):
                final_cat_5d.save_model(str(final_dir / "catboost_5d.cbm"))
            else:
                (final_dir / "catboost_5d.cbm").write_bytes(pickle.dumps(final_cat_5d))

            train_and_export_sequence_onnx(
                x_seq_final,
                y_1d_all,
                y_5d_all,
                final_dir / "seq_model.onnx",
                epochs=self.config.seq_epochs,
                random_state=self.config.random_state,
                use_torch=self.config.use_torch,
            )

            schema = FeatureSchema(
                eod_features=eod_feature_cols,
                seq_features=list(SEQUENCE_FEATURES),
                seq_len=self.config.seq_len,
                market=market,
            )
            schema_payload = {
                **schema.model_dump(mode="json"),
                "version": run_version,
                "created_at": created_at.isoformat(),
            }

            bundle_files: dict[str, bytes] = {
                "lgbm_1d.txt": (final_dir / "lgbm_1d.txt").read_bytes(),
                "lgbm_5d.txt": (final_dir / "lgbm_5d.txt").read_bytes(),
                "catboost_1d.cbm": (final_dir / "catboost_1d.cbm").read_bytes(),
                "catboost_5d.cbm": (final_dir / "catboost_5d.cbm").read_bytes(),
                "seq_model.onnx": (final_dir / "seq_model.onnx").read_bytes(),
                "meta.pkl": pickle.dumps(blender),
                "scaler.pkl": pickle.dumps(final_scaler),
                "feature_schema.json": json.dumps(schema_payload, indent=2).encode("utf-8"),
                "walkforward_report.json": report.model_dump_json(indent=2).encode("utf-8"),
            }

        prefix = self.store.save_bundle(market, run_version, bundle_files)
        promoted, gate_reasons = self.store.promote_version(
            market, run_version, report, self.thresholds
        )
        return TrainingResult(
            market=market,
            version=run_version,
            report=report,
            promoted=promoted,
            rejection_reasons=gate_reasons,
            artifact_prefix=prefix,
        )

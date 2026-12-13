from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockpulse.config import Market
from stockpulse.features import (
    EOD_BASE_FEATURES,
    add_cross_sectional_ranks,
    build_eod_features,
    build_sequence_tensors,
)
from stockpulse.inference import EnsemblePredictor, FeatureAttribution, PredictionOutput
from stockpulse.storage import LocalStorage
from stockpulse.training import (
    ArtifactStore,
    EnsembleTrainer,
    PromotionThresholds,
    TrainingConfig,
)


def _make_synthetic_panel(
    n_days: int = 120,
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    seed: int = 7,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(n_days)]

    bench_ret = rng.normal(0.0005, 0.008, size=n_days)
    bench_close = 100.0 * np.cumprod(1.0 + bench_ret)
    bench_open = bench_close * (1.0 + rng.normal(0.0, 0.002, size=n_days))
    bench_high = np.maximum(bench_open, bench_close) * 1.005
    bench_low = np.minimum(bench_open, bench_close) * 0.995
    benchmark_bars = pd.DataFrame(
        {
            "date": dates,
            "open": bench_open,
            "high": bench_high,
            "low": bench_low,
            "close": bench_close,
            "volume": rng.integers(5_000_000, 15_000_000, size=n_days),
        }
    )

    symbol_bars: dict[str, pd.DataFrame] = {}
    for idx, sym in enumerate(symbols):
        drift = 0.0012 if idx % 2 == 0 else -0.0004
        ret = bench_ret + drift + rng.normal(0.0, 0.012, size=n_days)
        close = (50.0 + 25.0 * idx) * np.cumprod(1.0 + ret)
        open_p = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.004, size=n_days))
        open_p[0] = close[0]
        high = np.maximum(open_p, close) * 1.01
        low = np.minimum(open_p, close) * 0.99
        symbol_bars[sym] = pd.DataFrame(
            {
                "date": dates,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": rng.integers(500_000, 3_000_000, size=n_days),
            }
        )
    return symbol_bars, benchmark_bars


def _train_promoted_bundle(
    tmp_path: Path,
) -> tuple[LocalStorage, str, dict[str, pd.DataFrame], pd.DataFrame]:
    storage = LocalStorage(tmp_path)
    symbol_bars, benchmark_bars = _make_synthetic_panel()
    cfg = TrainingConfig(
        n_splits=2,
        min_train_dates=30,
        val_dates=10,
        purge_gap=5,
        seq_len=10,
        lgbm_n_estimators=15,
        catboost_iterations=15,
        seq_epochs=2,
        use_torch=False,
        random_state=42,
    )
    permissive_gate = PromotionThresholds(
        min_oos_ic_5d=-1.0,
        max_oos_brier_5d=1.0,
        min_oos_accuracy_5d=0.0,
    )
    trainer = EnsembleTrainer(storage=storage, config=cfg, thresholds=permissive_gate)
    res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=symbol_bars,
        benchmark_bars=benchmark_bars,
        version="v20260708_test",
    )
    assert res.promoted is True
    return storage, res.version, symbol_bars, benchmark_bars


def test_ensemble_predictor_runs_end_to_end_cpu_inference_and_shap_top5(tmp_path: Path) -> None:
    storage, version, symbol_bars, benchmark_bars = _train_promoted_bundle(tmp_path)

    predictor = EnsemblePredictor.load(storage=storage, market=Market.US)
    assert predictor.version == version
    assert predictor.market is Market.US

    # Build latest EOD features + cross-sectional ranks + sequence tensors for inference
    frames: list[pd.DataFrame] = []
    seq_by_symbol: dict[str, np.ndarray] = {}
    for sym, bars in symbol_bars.items():
        feat = build_eod_features(bars, benchmark_bars, market=Market.US)
        feat["symbol"] = sym
        frames.append(feat)
        seq_dates, x_seq = build_sequence_tensors(
            bars, seq_len=predictor.schema.seq_len, benchmark_bars=benchmark_bars
        )
        assert len(seq_dates) > 0
        seq_by_symbol[sym] = x_seq[-1]

    panel = pd.concat(frames, ignore_index=True)
    panel = add_cross_sectional_ranks(panel, EOD_BASE_FEATURES, date_col="date")
    latest_date = panel["date"].max()
    latest_rows = panel[panel["date"] == latest_date].sort_values("symbol").reset_index(drop=True)
    symbols = latest_rows["symbol"].tolist()
    x_seq_batch = np.stack([seq_by_symbol[sym] for sym in symbols], axis=0)

    outputs = predictor.predict_batch(
        symbols=symbols,
        eod_features=latest_rows,
        x_seq=x_seq_batch,
        top_k_shap=5,
    )

    assert len(outputs) == len(symbols)
    for out, sym in zip(outputs, symbols, strict=True):
        assert isinstance(out, PredictionOutput)
        assert out.market is Market.US
        assert out.symbol == sym
        assert out.model_version == version
        assert 0.0 <= out.p_up_1d <= 1.0
        assert 0.0 <= out.p_up_5d <= 1.0
        assert np.isfinite(out.expected_return_5d)
        assert out.uncertainty >= 0.0
        assert set(out.branch_probs_1d.keys()) == {"lgbm", "catboost", "seq"}
        assert set(out.branch_probs_5d.keys()) == {"lgbm", "catboost", "seq"}
        assert len(out.shap_top5) == 5
        assert all(isinstance(item, FeatureAttribution) for item in out.shap_top5)
        abs_shaps = [abs(item.shap_value) for item in out.shap_top5]
        assert abs_shaps == sorted(abs_shaps, reverse=True)
        assert all(item.feature in predictor.schema.eod_features for item in out.shap_top5)

    # Single-symbol convenience path matches batch output
    single = predictor.predict_one(
        symbol=symbols[0],
        eod_row=latest_rows.iloc[0],
        x_seq=x_seq_batch[0],
    )
    assert single.p_up_5d == pytest.approx(outputs[0].p_up_5d, abs=1e-6)
    assert single.p_up_1d == pytest.approx(outputs[0].p_up_1d, abs=1e-6)
    assert [d.feature for d in single.shap_top5] == [d.feature for d in outputs[0].shap_top5]


def test_ensemble_predictor_raises_on_missing_active_version_and_missing_artifact(
    tmp_path: Path,
) -> None:
    empty_storage = LocalStorage(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="active"):
        EnsemblePredictor.load(storage=empty_storage, market=Market.US)

    storage, version, _, _ = _train_promoted_bundle(tmp_path / "corrupt")
    # Delete seq_model.onnx directly from storage to simulate incomplete artifact bundle
    prefix = ArtifactStore(storage).artifact_prefix(Market.US, version)
    onnx_path = storage.root / prefix / "seq_model.onnx"
    onnx_path.unlink()

    with pytest.raises(FileNotFoundError, match="seq_model.onnx"):
        EnsemblePredictor.load(storage=storage, market=Market.US, version=version)


def test_ensemble_predictor_rejects_feature_schema_and_sequence_shape_mismatch(
    tmp_path: Path,
) -> None:
    storage, _, _, _ = _train_promoted_bundle(tmp_path)
    predictor = EnsemblePredictor.load(storage=storage, market=Market.US)

    bad_df = pd.DataFrame({"wrong_col": [1.0]})
    valid_seq = np.zeros(
        (1, predictor.schema.seq_len, len(predictor.schema.seq_features)), dtype=np.float32
    )
    with pytest.raises(ValueError, match="Missing required EOD feature columns"):
        predictor.predict_batch(["AAA"], bad_df, valid_seq)

    good_df = pd.DataFrame([{col: 0.0 for col in predictor.schema.eod_features}])
    bad_seq = np.zeros(
        (1, predictor.schema.seq_len + 2, len(predictor.schema.seq_features)), dtype=np.float32
    )
    with pytest.raises(ValueError, match="Sequence tensor shape mismatch"):
        predictor.predict_batch(["AAA"], good_df, bad_seq)

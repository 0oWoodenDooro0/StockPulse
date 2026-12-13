from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from stockpulse.config import Market, WatchlistConfig
from stockpulse.storage import LocalStorage
from stockpulse.training.artifacts import (
    REQUIRED_ARTIFACT_FILES,
    ArtifactStore,
    FoldMetrics,
    PromotionThresholds,
    WalkForwardReport,
    evaluate_promotion_gate,
)
from stockpulse.training.colab_runner import SUPPORTED_COLAB_GPUS, ColabTrainingRunner
from stockpulse.training.colab_script import parse_args as parse_colab_args
from stockpulse.training.pipeline import EnsembleTrainer, MetaBlender, TrainingConfig
from stockpulse.training.seq_model import (
    predict_sequence_onnx,
    train_and_export_sequence_onnx,
)
from stockpulse.training.universe import (
    TW_CORE_UNIVERSE,
    US_CORE_UNIVERSE,
    build_training_universe,
)


def test_build_training_universe_merges_and_deduplicates() -> None:
    assert len(TW_CORE_UNIVERSE) >= 30
    assert len(US_CORE_UNIVERSE) >= 30

    watchlist = WatchlistConfig.from_symbols(
        tw=["2330", "9999", "2330"],
        us=["aapl", "PLTR", "SHOP"],
    )

    tw_pool = build_training_universe(Market.TW, watchlist=watchlist)
    assert "2330" in tw_pool
    assert "9999" in tw_pool
    assert len(tw_pool) == len(set(tw_pool))
    assert len(tw_pool) == len(set(TW_CORE_UNIVERSE)) + 1

    us_pool = build_training_universe(Market.US, watchlist=watchlist)
    assert "AAPL" in us_pool
    assert "SHOP" in us_pool
    assert len(us_pool) == len(set(us_pool))
    assert len(us_pool) == len(set(US_CORE_UNIVERSE)) + 1


def _sample_report(
    *,
    market: Market = Market.US,
    version: str = "v1",
    ic_5d: float = 0.05,
    brier_5d: float = 0.22,
    acc_5d: float = 0.56,
) -> WalkForwardReport:
    return WalkForwardReport(
        market=market,
        version=version,
        created_at=datetime.now(UTC),
        n_folds=2,
        n_samples=200,
        oos_ic_5d=ic_5d,
        oos_brier_1d=0.24,
        oos_brier_5d=brier_5d,
        oos_accuracy_1d=0.53,
        oos_accuracy_5d=acc_5d,
        oos_auc_5d=0.58,
        fold_metrics=[
            FoldMetrics(
                fold_id=0,
                n_train=100,
                n_val=50,
                ic_5d=ic_5d,
                brier_1d=0.24,
                brier_5d=brier_5d,
                accuracy_1d=0.53,
                accuracy_5d=acc_5d,
                auc_5d=0.58,
            )
        ],
    )


def test_promotion_gate_and_artifact_store(tmp_path) -> None:
    store = ArtifactStore(LocalStorage(tmp_path))
    assert store.read_active_version(Market.US) is None

    v1_files = {name: b"ok" for name in REQUIRED_ARTIFACT_FILES}
    prefix = store.save_bundle(Market.US, "v1", v1_files)
    assert prefix == "artifacts/us/v1"

    passing = _sample_report(version="v1", ic_5d=0.05, brier_5d=0.22, acc_5d=0.56)
    passed, reasons = store.promote_version(Market.US, "v1", passing)
    assert passed is True
    assert reasons == []
    active = store.read_active_version(Market.US)
    assert active is not None
    assert active.version == "v1"

    # Reject weaker v2 and preserve v1 as active
    failing = _sample_report(version="v2", ic_5d=-0.01, brier_5d=0.30, acc_5d=0.45)
    passed2, reasons2 = evaluate_promotion_gate(failing, PromotionThresholds())
    assert passed2 is False
    assert len(reasons2) == 3

    promoted2, reasons_store = store.promote_version(Market.US, "v2", failing)
    assert promoted2 is False
    assert reasons_store == reasons2
    active_after = store.read_active_version(Market.US)
    assert active_after is not None
    assert active_after.version == "v1"


def test_sequence_model_onnx_export_and_inference(tmp_path) -> None:
    assert "torch" not in sys.modules

    rng = np.random.default_rng(7)
    x_seq = rng.normal(size=(80, 12, 6)).astype(np.float32)
    signal = x_seq[:, -1, 0] + 0.5 * x_seq.mean(axis=1)[:, 1]
    y_1d = (signal > 0.0).astype(np.float32)
    y_5d = (signal + 0.2 * x_seq[:, -1, 2] > 0.0).astype(np.float32)

    onnx_path = tmp_path / "seq_model.onnx"
    train_and_export_sequence_onnx(x_seq, y_1d, y_5d, onnx_path)
    assert onnx_path.is_file()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert inputs[0].name == "sequence"
    assert outputs[0].name == "logits"

    batch = x_seq[:5]
    raw_out = sess.run(["logits"], {"sequence": batch})[0]
    assert raw_out.shape == (5, 2)
    assert raw_out.dtype == np.float32

    p1, p5 = predict_sequence_onnx(onnx_path, batch)
    assert p1.shape == (5,)
    assert p5.shape == (5,)
    assert np.all((p1 >= 0.0) & (p1 <= 1.0))
    assert np.all((p5 >= 0.0) & (p5 <= 1.0))


def _make_synthetic_panel(n_days: int = 95, n_symbols: int = 4, seed: int = 123):
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    bench_ret = rng.normal(0.0003, 0.008, size=n_days)
    bench_close = 4500.0 * np.cumprod(1.0 + bench_ret)
    benchmark_bars = pd.DataFrame(
        {
            "date": dates.date,
            "open": bench_close * (1.0 + rng.normal(0.0, 0.002, size=n_days)),
            "high": bench_close * 1.005,
            "low": bench_close * 0.995,
            "close": bench_close,
            "volume": rng.integers(1_000_000, 5_000_000, size=n_days),
        }
    )

    panel: dict[str, pd.DataFrame] = {}
    for i in range(n_symbols):
        sym = f"SYM{i}"
        ret = 0.5 * bench_ret + rng.normal(0.0005, 0.015, size=n_days)
        close = (100.0 + i * 25.0) * np.cumprod(1.0 + ret)
        open_p = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
        panel[sym] = pd.DataFrame(
            {
                "date": dates.date,
                "open": open_p,
                "high": np.maximum(open_p, close) * 1.01,
                "low": np.minimum(open_p, close) * 0.99,
                "close": close,
                "volume": rng.integers(100_000, 1_000_000, size=n_days),
            }
        )
    return panel, benchmark_bars


def test_ensemble_trainer_end_to_end_and_promotion_gate(tmp_path) -> None:
    storage = LocalStorage(tmp_path)
    panel, benchmark_bars = _make_synthetic_panel(n_days=95, n_symbols=4, seed=42)

    cfg = TrainingConfig(
        n_splits=2,
        min_train_dates=40,
        val_dates=12,
        purge_gap=5,
        seq_len=15,
        lgbm_n_estimators=12,
        catboost_iterations=12,
        seq_epochs=2,
        use_torch=False,
    )

    # First run with permissive thresholds -> should promote v1
    permissive = PromotionThresholds(
        min_oos_ic_5d=-1.0,
        max_oos_brier_5d=1.0,
        min_oos_accuracy_5d=0.0,
    )
    trainer_pass = EnsembleTrainer(storage=storage, config=cfg, thresholds=permissive)
    res_pass = trainer_pass.train_from_panel(
        market=Market.US,
        panel_by_symbol=panel,
        benchmark_bars=benchmark_bars,
        version="v20260101",
    )

    assert res_pass.promoted is True
    assert res_pass.rejection_reasons == []
    for filename in REQUIRED_ARTIFACT_FILES:
        assert storage.exists(f"{res_pass.artifact_prefix}/{filename}")

    store = ArtifactStore(storage)
    active = store.read_active_version(Market.US)
    assert active is not None
    assert active.version == "v20260101"

    # Verify exported ONNX model runs in onnxruntime with exact shape
    onnx_bytes = storage.read_bytes(f"{res_pass.artifact_prefix}/seq_model.onnx")
    sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    dummy_seq = np.zeros((3, cfg.seq_len, 6), dtype=np.float32)
    logits = sess.run(["logits"], {"sequence": dummy_seq})[0]
    assert logits.shape == (3, 2)

    # Second run with impossible thresholds -> should reject v2 and preserve v1 active
    strict = PromotionThresholds(
        min_oos_ic_5d=0.99,
        max_oos_brier_5d=0.01,
        min_oos_accuracy_5d=0.99,
    )
    trainer_fail = EnsembleTrainer(storage=storage, config=cfg, thresholds=strict)
    res_fail = trainer_fail.train_from_panel(
        market=Market.US,
        panel_by_symbol=panel,
        benchmark_bars=benchmark_bars,
        version="v20260102",
    )
    assert res_fail.promoted is False
    assert len(res_fail.rejection_reasons) >= 1
    active_after = store.read_active_version(Market.US)
    assert active_after is not None
    assert active_after.version == "v20260101"


def test_meta_blender_predict_shapes() -> None:
    rng = np.random.default_rng(1)
    p1 = rng.uniform(0.2, 0.8, size=(30, 3))
    p5 = rng.uniform(0.2, 0.8, size=(30, 3))
    y1 = (p1.mean(axis=1) > 0.5).astype(float)
    y5 = (p5.mean(axis=1) > 0.5).astype(float)
    r5 = (p5.mean(axis=1) - 0.5) * 0.1

    blender = MetaBlender().fit(p1, p5, y1, y5, r5)
    out_p1, out_p5, out_ret, unc = blender.predict(p1[:4], p5[:4])
    assert out_p1.shape == (4,)
    assert out_p5.shape == (4,)
    assert out_ret.shape == (4,)
    assert unc.shape == (4,)
    assert np.all((out_p1 >= 0.0) & (out_p1 <= 1.0))
    assert np.all((out_p5 >= 0.0) & (out_p5 <= 1.0))
    assert np.all(unc >= 0.0)


def test_colab_runner_gpu_validation_and_dry_run(tmp_path) -> None:
    assert frozenset({"T4", "L4", "G4", "A100", "H100"}) == SUPPORTED_COLAB_GPUS
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> None:
        calls.append(cmd)

    runner = ColabTrainingRunner(command_runner=fake_runner, colab_binary="colab")

    with pytest.raises(ValueError, match="Unsupported GPU"):
        runner.run(
            market=Market.TW,
            gpu="V100",
            output_dir=tmp_path / "out",
            version="v1",
            dry_run=True,
        )

    dry_res = runner.run(
        market=Market.TW,
        gpu="L4",
        output_dir=tmp_path / "out",
        version="v1",
        dry_run=True,
    )
    assert dry_res.dry_run is True
    assert dry_res.local_artifact_dir == tmp_path / "out" / "artifacts" / "tw" / "v1"
    assert calls == []
    assert dry_res.commands[0] == ["colab", "new", "-s", dry_res.session_name, "--gpu", "L4"]
    assert dry_res.commands[1][:4] == ["colab", "install", "-s", dry_res.session_name]
    assert dry_res.commands[2][1] == "upload"
    assert dry_res.commands[2][-1] == "/content/stockpulse_src.zip"
    assert dry_res.commands[3][1] == "upload"
    assert dry_res.commands[3][-1] == "/content/colab_train.py"
    assert dry_res.commands[4][1] == "exec"
    assert dry_res.commands[-1] == ["colab", "stop", "-s", dry_res.session_name]


def test_colab_runner_packages_src_and_wrapper_adds_sys_path(tmp_path) -> None:
    captured: dict[str, object] = {}

    def inspecting_runner(cmd: list[str]) -> None:
        if len(cmd) > 1 and cmd[1] == "upload" and cmd[-1] == "/content/stockpulse_src.zip":
            import zipfile

            with zipfile.ZipFile(cmd[4], "r") as zf:
                captured["zip_names"] = zf.namelist()
        if len(cmd) > 1 and cmd[1] == "exec":
            wrapper_idx = cmd.index("-f") + 1
            captured["wrapper_text"] = Path(cmd[wrapper_idx]).read_text(encoding="utf-8")

    runner = ColabTrainingRunner(command_runner=inspecting_runner, colab_binary="colab")
    res = runner.run(
        market=Market.TW,
        gpu="L4",
        output_dir=tmp_path / "out",
        version="v_pkg",
    )
    assert res.local_artifact_dir == tmp_path / "out" / "artifacts" / "tw" / "v_pkg"
    zip_names = captured["zip_names"]
    assert isinstance(zip_names, list)
    assert any(name == "stockpulse/__init__.py" for name in zip_names)
    assert any(name == "stockpulse/training/colab_script.py" for name in zip_names)
    wrapper_text = str(captured["wrapper_text"])
    assert "/content/stockpulse_src.zip" in wrapper_text
    assert "/content/src" in wrapper_text
    assert "sys.path" in wrapper_text


def test_colab_runner_guaranteed_stop_on_exec_failure(tmp_path) -> None:
    calls: list[list[str]] = []

    def failing_runner(cmd: list[str]) -> None:
        calls.append(cmd)
        if len(cmd) > 1 and cmd[1] == "exec":
            raise RuntimeError("Colab exec timed out")

    runner = ColabTrainingRunner(command_runner=failing_runner, colab_binary="colab")
    with pytest.raises(RuntimeError, match="Colab exec timed out"):
        runner.run(
            market=Market.US,
            gpu="T4",
            output_dir=tmp_path / "out",
            version="v2",
            env={"FINMIND_TOKEN": "tok123"},
        )

    subcommands = [cmd[1] for cmd in calls]
    assert subcommands == ["new", "install", "upload", "upload", "exec", "stop"]
    assert calls[-1] == ["colab", "stop", "-s", calls[0][3]]
    exec_cmd = calls[4]
    assert "--timeout" in exec_cmd
    assert "--env" in exec_cmd
    assert "FINMIND_TOKEN=tok123" in exec_cmd


def test_training_config_regularization_defaults_and_validation() -> None:
    from pydantic import ValidationError

    cfg = TrainingConfig()
    assert cfg.lgbm_max_depth == 4
    assert cfg.lgbm_num_leaves == 15
    assert cfg.lgbm_min_child_samples == 40
    assert cfg.lgbm_colsample_bytree == 0.7
    assert cfg.lgbm_subsample == 0.8
    assert cfg.lgbm_reg_lambda == 5.0
    assert cfg.catboost_l2_leaf_reg == 10.0

    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_max_depth=0)
    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_num_leaves=1)
    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_min_child_samples=1)
    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_colsample_bytree=0.0)
    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_subsample=1.5)
    with pytest.raises(ValidationError):
        TrainingConfig(lgbm_reg_lambda=-1.0)
    with pytest.raises(ValidationError):
        TrainingConfig(catboost_l2_leaf_reg=-0.5)


def test_ensemble_trainer_us_macro_features_and_regularization(tmp_path) -> None:
    import json as _json

    import pandas as pd
    from catboost import CatBoostClassifier

    from stockpulse.features import US_MACRO_FEATURES

    storage = LocalStorage(tmp_path)
    panel, benchmark_bars = _make_synthetic_panel(n_days=95, n_symbols=3, seed=9)

    macro_dates = benchmark_bars["date"]
    rng = np.random.default_rng(5)
    vix_close = 18.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=len(macro_dates)))
    tnx_close = 4.2 + np.cumsum(rng.normal(0.0, 0.03, size=len(macro_dates)))
    vix_bars = pd.DataFrame(
        {
            "date": macro_dates,
            "open": vix_close,
            "high": vix_close * 1.05,
            "low": vix_close * 0.95,
            "close": vix_close,
            "volume": np.zeros(len(macro_dates)),
        }
    )
    tnx_bars = pd.DataFrame(
        {
            "date": macro_dates,
            "open": tnx_close,
            "high": tnx_close * 1.01,
            "low": tnx_close * 0.99,
            "close": tnx_close,
            "volume": np.zeros(len(macro_dates)),
        }
    )

    cfg = TrainingConfig(
        n_splits=2,
        min_train_dates=40,
        val_dates=12,
        purge_gap=5,
        seq_len=15,
        lgbm_n_estimators=10,
        catboost_iterations=10,
        seq_epochs=2,
        use_torch=False,
        lgbm_max_depth=3,
        lgbm_num_leaves=7,
        lgbm_min_child_samples=8,
        lgbm_colsample_bytree=0.6,
        lgbm_subsample=0.9,
        lgbm_reg_lambda=6.5,
        catboost_l2_leaf_reg=12.0,
    )
    trainer = EnsembleTrainer(
        storage=storage,
        config=cfg,
        thresholds=PromotionThresholds(
            min_oos_ic_5d=-1.0,
            max_oos_brier_5d=1.0,
            min_oos_accuracy_5d=0.0,
        ),
    )
    res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=panel,
        benchmark_bars=benchmark_bars,
        vix_bars=vix_bars,
        tnx_bars=tnx_bars,
        version="v_macro_reg",
    )

    schema_raw = _json.loads(
        storage.read_bytes(f"{res.artifact_prefix}/feature_schema.json")
    )
    for col in US_MACRO_FEATURES:
        assert col in schema_raw["eod_features"]

    # LightGBM text artifacts record the configured regularization parameters
    lgbm_txt = storage.read_bytes(f"{res.artifact_prefix}/lgbm_1d.txt").decode("utf-8")
    assert "[max_depth: 3]" in lgbm_txt
    assert "[num_leaves: 7]" in lgbm_txt
    assert "[min_data_in_leaf: 8]" in lgbm_txt
    assert "[bagging_fraction: 0.9]" in lgbm_txt
    assert "[bagging_freq: 1]" in lgbm_txt
    assert "[feature_fraction: 0.6]" in lgbm_txt
    assert "[lambda_l2: 6.5]" in lgbm_txt

    # CatBoost artifact retains l2_leaf_reg across save/load
    cat = CatBoostClassifier()
    cat.load_model(str(tmp_path / res.artifact_prefix / "catboost_1d.cbm"))
    assert float(cat.get_params()["l2_leaf_reg"]) == pytest.approx(12.0)


def test_colab_runner_forwards_target_mode(tmp_path) -> None:
    captured: dict[str, object] = {}

    def inspecting_runner(cmd: list[str]) -> None:
        if len(cmd) > 1 and cmd[1] == "exec":
            wrapper_idx = cmd.index("-f") + 1
            captured["wrapper_text"] = Path(cmd[wrapper_idx]).read_text(encoding="utf-8")

    runner = ColabTrainingRunner(command_runner=inspecting_runner, colab_binary="colab")
    runner.run(
        market=Market.US,
        gpu="L4",
        output_dir=tmp_path / "out",
        version="v_tm",
        target_mode="absolute",
    )
    wrapper_text = str(captured["wrapper_text"])
    assert "--target-mode" in wrapper_text
    assert "absolute" in wrapper_text


def test_colab_script_target_mode_parsing(tmp_path) -> None:
    ns = parse_colab_args(["--market", "us", "--output-dir", str(tmp_path)])
    assert ns.target_mode == "alpha"

    ns_abs = parse_colab_args(
        [
            "--market",
            "us",
            "--output-dir",
            str(tmp_path),
            "--target-mode",
            "absolute",
        ]
    )
    assert ns_abs.target_mode == "absolute"


def test_colab_script_argument_parsing(tmp_path) -> None:
    ns = parse_colab_args(
        [
            "--market",
            "tw",
            "--output-dir",
            str(tmp_path),
            "--version",
            "v20260101",
            "--lookback-days",
            "365",
            "--symbols",
            "2330,2317",
        ]
    )
    assert ns.market == "tw"
    assert ns.version == "v20260101"
    assert ns.lookback_days == 365
    assert ns.symbols == "2330,2317"


def test_colab_script_accepts_both_finmind_token_env_vars(monkeypatch, tmp_path) -> None:
    from stockpulse.training import colab_script

    captured_tokens: list[str | None] = []

    class DummyProvider:
        def __init__(self, finmind_token: str | None = None) -> None:
            captured_tokens.append(finmind_token)

        def fetch_daily_history(self, *_args, **_kwargs):
            import pandas as pd

            return pd.DataFrame()

    class DummyTrainer:
        def __init__(self, **_kwargs) -> None:
            pass

        def train_from_panel(self, **_kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(
                market=Market.TW,
                version="v1",
                promoted=False,
                report=SimpleNamespace(oos_ic_5d=0.0, oos_brier_5d=0.25, oos_accuracy_5d=0.5),
                rejection_reasons=[],
                artifact_prefix="artifacts/tw/v1",
            )

    monkeypatch.setattr(colab_script, "TWMarketProvider", DummyProvider)
    monkeypatch.setattr(colab_script, "EnsembleTrainer", DummyTrainer)

    monkeypatch.delenv("FINMIND_TOKEN", raising=False)
    monkeypatch.setenv("STOCKPULSE_FINMIND_TOKEN", "legacy_tok")
    colab_script.main(["--market", "tw", "--output-dir", str(tmp_path), "--symbols", "2330"])

    monkeypatch.setenv("FINMIND_TOKEN", "primary_tok")
    colab_script.main(["--market", "tw", "--output-dir", str(tmp_path), "--symbols", "2330"])

    assert captured_tokens == ["legacy_tok", "primary_tok"]


def test_training_config_defaults_to_alpha_and_meta_blender_uses_calibrated_cv() -> None:
    from sklearn.calibration import CalibratedClassifierCV

    cfg = TrainingConfig()
    assert cfg.target_mode == "alpha"

    rng = np.random.default_rng(7)
    x1 = rng.uniform(0.2, 0.8, size=(30, 3))
    x5 = rng.uniform(0.2, 0.8, size=(30, 3))
    y1 = np.array([0, 1] * 15, dtype=np.float64)
    y5 = np.array([0, 0, 1, 1] * 7 + [0, 1], dtype=np.float64)
    r5 = np.where(y5 > 0.5, 0.03, -0.02)

    blender = MetaBlender(random_state=42).fit(x1, x5, y1, y5, r5)
    assert isinstance(blender.clf_1d, CalibratedClassifierCV)
    assert isinstance(blender.clf_5d, CalibratedClassifierCV)


def test_ensemble_trainer_evaluates_oos_metrics_out_of_fold(monkeypatch, tmp_path) -> None:
    import stockpulse.training.pipeline as pipe_mod

    # Make MetaBlender.predict return an inverted/adversarial prediction if called for OOS eval
    orig_predict = MetaBlender.predict

    def poisoned_predict(self, bp1, bp5):
        p1, p5, er, unc = orig_predict(self, bp1, bp5)
        return 1.0 - p1, 1.0 - p5, er, unc

    monkeypatch.setattr(pipe_mod.MetaBlender, "predict", poisoned_predict)

    panel, bench = _make_synthetic_panel(n_days=140, n_symbols=3)
    trainer = EnsembleTrainer(
        storage=LocalStorage(tmp_path),
        config=TrainingConfig(
            n_splits=2,
            min_train_dates=60,
            val_dates=20,
            purge_gap=5,
            seq_len=20,
            lgbm_n_estimators=10,
            catboost_iterations=10,
            seq_epochs=2,
            use_torch=False,
        ),
        thresholds=PromotionThresholds(
            min_oos_ic_5d=-1.0,
            max_oos_brier_5d=1.0,
            min_oos_accuracy_5d=0.0,
        ),
    )
    res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=panel,
        benchmark_bars=bench,
        version="v_oos_check",
    )
    # OOS metrics must match out-of-fold fold_metrics, NOT poisoned MetaBlender.predict
    fold_accs = [fm.accuracy_5d for fm in res.report.fold_metrics]
    assert np.isclose(res.report.oos_accuracy_5d, float(np.mean(fold_accs)), atol=1e-6)


def test_ensemble_trainer_us_sector_etf_features_in_schema_and_excluded_from_tw(
    tmp_path,
) -> None:
    import json as _json

    from stockpulse.features import US_SECTOR_FEATURES

    storage = LocalStorage(tmp_path)
    raw_panel, benchmark_bars = _make_synthetic_panel(n_days=95, n_symbols=3, seed=17)
    us_panel = {
        "NVDA": raw_panel["SYM0"],
        "GOOGL": raw_panel["SYM1"],
        "JPM": raw_panel["SYM2"],
    }
    sector_panel, _ = _make_synthetic_panel(n_days=95, n_symbols=3, seed=29)
    sector_bars_by_etf = {
        "XLK": sector_panel["SYM0"],
        "XLC": sector_panel["SYM1"],
        "XLF": sector_panel["SYM2"],
    }

    cfg = TrainingConfig(
        n_splits=2,
        min_train_dates=40,
        val_dates=12,
        purge_gap=5,
        seq_len=15,
        lgbm_n_estimators=10,
        catboost_iterations=10,
        seq_epochs=2,
        use_torch=False,
    )
    trainer = EnsembleTrainer(
        storage=storage,
        config=cfg,
        thresholds=PromotionThresholds(
            min_oos_ic_5d=-1.0, max_oos_brier_5d=1.0, min_oos_accuracy_5d=0.0
        ),
    )

    us_res = trainer.train_from_panel(
        market=Market.US,
        panel_by_symbol=us_panel,
        benchmark_bars=benchmark_bars,
        sector_bars_by_etf=sector_bars_by_etf,
        version="v_us_sector",
    )
    us_schema = _json.loads(
        storage.read_bytes(f"{us_res.artifact_prefix}/feature_schema.json")
    )
    for col in US_SECTOR_FEATURES:
        assert col in us_schema["eod_features"]

    tw_res = trainer.train_from_panel(
        market=Market.TW,
        panel_by_symbol=raw_panel,
        benchmark_bars=benchmark_bars,
        version="v_tw_no_sector",
    )
    tw_schema = _json.loads(
        storage.read_bytes(f"{tw_res.artifact_prefix}/feature_schema.json")
    )
    for col in US_SECTOR_FEATURES:
        assert col not in tw_schema["eod_features"]


def test_colab_runner_and_script_forward_val_dates_and_fetch_us_sector_etfs(
    monkeypatch, tmp_path
) -> None:
    from types import SimpleNamespace

    from stockpulse.training import colab_script

    captured_wrapper: dict[str, str] = {}

    def inspecting_runner(cmd: list[str]) -> None:
        if len(cmd) > 1 and cmd[1] == "exec":
            wrapper_idx = cmd.index("-f") + 1
            captured_wrapper["text"] = Path(cmd[wrapper_idx]).read_text(encoding="utf-8")

    runner = ColabTrainingRunner(command_runner=inspecting_runner, colab_binary="colab")
    runner.run(
        market=Market.US,
        gpu="L4",
        output_dir=tmp_path / "out",
        version="v_val40",
        val_dates=40,
    )
    assert "--val-dates" in captured_wrapper["text"]
    assert "40" in captured_wrapper["text"]

    ns_default = parse_colab_args(["--market", "us", "--output-dir", str(tmp_path)])
    assert ns_default.val_dates == 20
    ns_custom = parse_colab_args(
        ["--market", "us", "--output-dir", str(tmp_path), "--val-dates", "40"]
    )
    assert ns_custom.val_dates == 40
    with pytest.raises(SystemExit):
        parse_colab_args(["--market", "us", "--output-dir", str(tmp_path), "--val-dates", "4"])

    fetched_symbols: list[str] = []
    captured_train_kwargs: dict[str, object] = {}

    class DummyUSProvider:
        def fetch_daily_history(self, symbol: str, *_args, **_kwargs):
            from datetime import date as _date

            import pandas as pd

            fetched_symbols.append(symbol)
            return pd.DataFrame(
                {
                    "date": [_date(2025, 1, 2)],
                    "open": [100.0],
                    "high": [101.0],
                    "low": [99.0],
                    "close": [100.5],
                    "volume": [1000.0],
                }
            )

    class CapturingTrainer:
        def __init__(self, *, storage, config: TrainingConfig) -> None:
            captured_train_kwargs["config"] = config

        def train_from_panel(self, **kwargs):
            captured_train_kwargs.update(kwargs)
            return SimpleNamespace(
                market=Market.US,
                version="v1",
                promoted=False,
                report=SimpleNamespace(oos_ic_5d=0.0, oos_brier_5d=0.25, oos_accuracy_5d=0.5),
                rejection_reasons=[],
                artifact_prefix="artifacts/us/v1",
            )

    monkeypatch.setattr(colab_script, "USMarketProvider", DummyUSProvider)
    monkeypatch.setattr(colab_script, "EnsembleTrainer", CapturingTrainer)

    rc = colab_script.main(
        [
            "--market",
            "us",
            "--output-dir",
            str(tmp_path),
            "--symbols",
            "NVDA,GOOGL",
            "--val-dates",
            "40",
        ]
    )
    assert rc == 0
    assert captured_train_kwargs["config"].val_dates == 40  # type: ignore[union-attr]
    assert "XLK" in fetched_symbols
    assert "XLC" in fetched_symbols
    sector_map = captured_train_kwargs["sector_bars_by_etf"]
    assert isinstance(sector_map, dict)
    assert set(sector_map.keys()) == {"XLK", "XLC"}


def test_colab_runner_adc_auth_flag_validation_and_devnull_stdin(monkeypatch, tmp_path) -> None:
    import subprocess

    runner = ColabTrainingRunner(colab_binary="colab")
    dry_res = runner.run(
        market=Market.US,
        gpu="L4",
        output_dir=tmp_path / "out",
        version="v_adc",
        dry_run=True,
        auth="adc",
    )
    assert len(dry_res.commands) > 0
    for cmd in dry_res.commands:
        assert cmd[:3] == ["colab", "--auth", "adc"]
    assert dry_res.commands[0][3] == "new"
    assert dry_res.commands[-1][3] == "stop"

    with pytest.raises(ValueError, match="auth"):
        runner.run(
            market=Market.US,
            gpu="L4",
            output_dir=tmp_path / "out",
            version="v_bad",
            dry_run=True,
            auth="kerberos",
        )

    # _default_run must pass stdin=DEVNULL so headless runs fail fast instead of hanging
    seen_kwargs: dict[str, object] = {}

    def fake_subprocess_run(cmd, **kwargs):
        seen_kwargs.update(kwargs)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_subprocess_run)
    runner._default_run(["colab", "--auth", "adc", "status"])
    assert seen_kwargs.get("stdin") is subprocess.DEVNULL

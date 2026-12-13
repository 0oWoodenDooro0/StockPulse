from __future__ import annotations

import math
import pickle
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from stockpulse.config import Market
from stockpulse.features import (
    EOD_BASE_FEATURES,
    INTRADAY_FEATURES,
    SEQUENCE_FEATURES,
    TW_CHIP_FEATURES,
    US_MACRO_FEATURES,
    FeatureSchema,
    FoldScaler,
    WalkForwardFold,
    WalkForwardSplitter,
    add_cross_sectional_ranks,
    build_eod_features,
    build_forward_labels,
    build_intraday_confirmation,
    build_sequence_tensors,
)
from stockpulse.market.models import IntradaySnapshot


def _make_bars(
    n_days: int = 100,
    start: date = date(2025, 1, 2),
    seed: int = 42,
    base_price: float = 100.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    rets = rng.normal(0.0005, 0.015, size=n_days)
    close = base_price * np.cumprod(1.0 + rets)
    prev_close = np.concatenate([[base_price], close[:-1]])
    open_p = prev_close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.012, size=n_days))
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.012, size=n_days))
    volume = rng.integers(100_000, 1_000_000, size=n_days).astype(float)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_p,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def test_feature_schema_and_constants() -> None:
    assert len(EOD_BASE_FEATURES) >= 15
    assert "open_gap" in EOD_BASE_FEATURES
    assert "ret_1d" in EOD_BASE_FEATURES
    assert "rsi_14" in EOD_BASE_FEATURES
    assert len(TW_CHIP_FEATURES) >= 4
    assert INTRADAY_FEATURES == [
        "gap_from_prev_close_pct",
        "change_from_open_pct",
        "intraday_range_position",
        "relative_volume_1h_20d",
    ]
    assert len(SEQUENCE_FEATURES) >= 5

    schema = FeatureSchema(
        eod_features=EOD_BASE_FEATURES,
        seq_features=SEQUENCE_FEATURES,
        seq_len=60,
        market=Market.US,
    )
    assert schema.seq_len == 60
    assert schema.market is Market.US


def test_intraday_confirmation_with_and_without_history() -> None:
    snap = IntradaySnapshot(
        market=Market.US,
        symbol="AAPL",
        as_of=datetime(2026, 3, 2, 10, 30, tzinfo=UTC),
        prev_close=Decimal("100.00"),
        open_price=Decimal("102.00"),
        price_1h=Decimal("103.00"),
        high_1h=Decimal("104.00"),
        low_1h=Decimal("100.00"),
        volume_1h=3000,
        gap_from_prev_close_pct=Decimal("0.02"),
        change_from_open_pct=Decimal("0.00980392"),
        source="yfinance",
    )

    with_hist = build_intraday_confirmation(snap, historical_1h_volumes=[1000, 2000, 1500])
    assert with_hist.gap_from_prev_close_pct == pytest.approx(0.02)
    assert with_hist.change_from_open_pct == pytest.approx(0.00980392)
    assert with_hist.intraday_range_position == pytest.approx(0.75)
    assert with_hist.relative_volume_1h_20d == pytest.approx(3000.0 / 1500.0)

    no_hist = build_intraday_confirmation(snap, historical_1h_volumes=None)
    assert math.isnan(no_hist.relative_volume_1h_20d)

    empty_hist = build_intraday_confirmation(snap, historical_1h_volumes=[0, float("nan")])
    assert math.isnan(empty_hist.relative_volume_1h_20d)



def test_build_eod_features_anti_leakage_and_open_gap() -> None:
    bars = _make_bars(100, seed=1)
    bench = _make_bars(100, seed=2, base_price=5000.0)

    feat_orig = build_eod_features(bars, bench, market=Market.US)
    assert list(feat_orig["date"]) == list(bars["date"])
    for col in EOD_BASE_FEATURES:
        assert col in feat_orig.columns

    # Pick target index t = 75 (after 60d warmup)
    t_idx = 75
    t_date = bars.loc[t_idx, "date"]
    expected_gap = bars.loc[t_idx, "open"] / bars.loc[t_idx - 1, "close"] - 1.0
    assert feat_orig.loc[t_idx, "open_gap"] == pytest.approx(expected_gap)

    # Mutate date t's close, high, low, volume AND all future dates > t
    bars_mut = bars.copy()
    bars_mut.loc[t_idx, ["high", "low", "close", "volume"]] = [9999.0, 1.0, 8888.0, 9e9]
    bars_mut.loc[t_idx + 1 :, ["open", "high", "low", "close", "volume"]] = 7777.0
    bench_mut = bench.copy()
    bench_mut.loc[t_idx, ["high", "low", "close", "volume"]] = [99999.0, 10.0, 88888.0, 9e9]
    bench_mut.loc[t_idx + 1 :, ["open", "high", "low", "close", "volume"]] = 12345.0

    feat_mut = build_eod_features(bars_mut, bench_mut, market=Market.US)

    row_orig = feat_orig.loc[feat_orig["date"] == t_date, EOD_BASE_FEATURES].to_numpy()
    row_mut = feat_mut.loc[feat_mut["date"] == t_date, EOD_BASE_FEATURES].to_numpy()
    np.testing.assert_array_equal(row_orig, row_mut)


def test_build_eod_features_tw_chips_margin_anti_leakage() -> None:
    bars = _make_bars(90, seed=3)
    bench = _make_bars(90, seed=4, base_price=20000.0)
    dates = bars["date"]
    chips = pd.DataFrame(
        {
            "date": dates,
            "foreign_net": np.arange(90, dtype=float) * 100.0,
            "trust_net": np.arange(90, dtype=float) * 50.0,
            "dealer_net": np.arange(90, dtype=float) * -10.0,
        }
    )
    margin = pd.DataFrame(
        {
            "date": dates,
            "margin_balance": 10000.0 + np.arange(90, dtype=float) * 20.0,
            "margin_balance_change": np.full(90, 20.0),
            "short_balance": 1000.0 + np.arange(90, dtype=float) * 5.0,
            "short_balance_change": np.full(90, 5.0),
        }
    )

    feat_tw = build_eod_features(bars, bench, chips=chips, margin=margin, market=Market.TW)
    for col in EOD_BASE_FEATURES + TW_CHIP_FEATURES:
        assert col in feat_tw.columns

    t_idx = 70
    chips_mut = chips.copy()
    chips_mut.loc[t_idx:, ["foreign_net", "trust_net", "dealer_net"]] = 999_999.0
    margin_mut = margin.copy()
    margin_mut.loc[t_idx:, ["margin_balance", "margin_balance_change", "short_balance"]] = 999_999.0

    feat_tw_mut = build_eod_features(
        bars, bench, chips=chips_mut, margin=margin_mut, market=Market.TW
    )
    cols = EOD_BASE_FEATURES + TW_CHIP_FEATURES
    np.testing.assert_array_equal(
        feat_tw.loc[t_idx, cols].to_numpy(),
        feat_tw_mut.loc[t_idx, cols].to_numpy(),
    )


def test_build_eod_features_us_macro_anti_leakage_and_nan_fallback() -> None:
    bars = _make_bars(100, seed=21)
    bench = _make_bars(100, seed=22, base_price=5000.0)
    vix = _make_bars(100, seed=23, base_price=18.0)
    tnx = _make_bars(100, seed=24, base_price=4.2)

    feat = build_eod_features(bars, bench, market=Market.US, vix_bars=vix, tnx_bars=tnx)
    assert list(feat["date"]) == list(bars["date"])
    for col in US_MACRO_FEATURES:
        assert col in feat.columns

    # Hand-computed t-1 semantics on aligned dates (same calendar grid as _make_bars)
    t_idx = 80
    t_date = bars.loc[t_idx, "date"]
    assert feat.loc[t_idx, "vix_close_lag1"] == pytest.approx(vix.loc[t_idx - 1, "close"])
    assert feat.loc[t_idx, "tnx_close_lag1"] == pytest.approx(tnx.loc[t_idx - 1, "close"])
    assert feat.loc[t_idx, "vix_ret_5d"] == pytest.approx(
        vix.loc[t_idx - 1, "close"] / vix.loc[t_idx - 6, "close"] - 1.0
    )
    assert feat.loc[t_idx, "tnx_chg_5d"] == pytest.approx(
        tnx.loc[t_idx - 1, "close"] - tnx.loc[t_idx - 6, "close"]
    )

    # Mutate ^VIX/^TNX at date t AND all dates > t -> features at t bitwise-identical
    vix_mut = vix.copy()
    vix_mut.loc[t_idx:, ["open", "high", "low", "close", "volume"]] = 999.0
    tnx_mut = tnx.copy()
    tnx_mut.loc[t_idx:, ["open", "high", "low", "close", "volume"]] = 123.0
    feat_mut = build_eod_features(
        bars, bench, market=Market.US, vix_bars=vix_mut, tnx_bars=tnx_mut
    )
    np.testing.assert_array_equal(
        feat.loc[feat["date"] == t_date, US_MACRO_FEATURES].to_numpy(),
        feat_mut.loc[feat_mut["date"] == t_date, US_MACRO_FEATURES].to_numpy(),
    )

    # TW market never emits US macro columns even when macro bars are supplied
    feat_tw = build_eod_features(
        bars, bench, market=Market.TW, vix_bars=vix, tnx_bars=tnx
    )
    for col in US_MACRO_FEATURES:
        assert col not in feat_tw.columns

    # None or empty macro bars -> columns present, cleanly all-NaN
    for vix_arg, tnx_arg in (
        (None, None),
        (pd.DataFrame(), pd.DataFrame(columns=["date", "close"])),
    ):
        feat_nan = build_eod_features(
            bars, bench, market=Market.US, vix_bars=vix_arg, tnx_bars=tnx_arg
        )
        for col in US_MACRO_FEATURES:
            assert col in feat_nan.columns
            assert feat_nan[col].isna().all()


def test_build_eod_features_us_sector_relative_strength_anti_leakage_and_mapping() -> None:
    from stockpulse.features import US_SECTOR_FEATURES, resolve_us_sector_etf
    from stockpulse.training.universe import US_CORE_UNIVERSE

    # Every core US ticker maps to a valid SPDR sector ETF; unmapped tickers return None
    for sym in US_CORE_UNIVERSE:
        assert resolve_us_sector_etf(sym) is not None
    assert resolve_us_sector_etf("nvda") == "XLK"
    assert resolve_us_sector_etf("GOOGL") == "XLC"
    assert resolve_us_sector_etf("VOO") == "SPY"
    assert resolve_us_sector_etf("UNMAPPED_TICKER") is None

    bars = _make_bars(100, seed=31)
    bench = _make_bars(100, seed=32, base_price=5000.0)
    sector = _make_bars(100, seed=33, base_price=200.0)

    feat = build_eod_features(bars, bench, market=Market.US, sector_bars=sector)
    for col in US_SECTOR_FEATURES:
        assert col in feat.columns

    # Hand-computed strictly t-1 relative strength values
    t_idx = 80
    t_date = bars.loc[t_idx, "date"]
    expected_sector_ret_5d = sector.loc[t_idx - 1, "close"] / sector.loc[t_idx - 6, "close"] - 1.0
    expected_sector_ret_20d = (
        sector.loc[t_idx - 1, "close"] / sector.loc[t_idx - 21, "close"] - 1.0
    )
    expected_bench_ret_5d = bench.loc[t_idx - 1, "close"] / bench.loc[t_idx - 6, "close"] - 1.0
    expected_bench_ret_20d = bench.loc[t_idx - 1, "close"] / bench.loc[t_idx - 21, "close"] - 1.0
    expected_stock_ret_5d = bars.loc[t_idx - 1, "close"] / bars.loc[t_idx - 6, "close"] - 1.0
    expected_stock_ret_20d = bars.loc[t_idx - 1, "close"] / bars.loc[t_idx - 21, "close"] - 1.0

    assert feat.loc[t_idx, "sector_ret_5d"] == pytest.approx(expected_sector_ret_5d)
    assert feat.loc[t_idx, "sector_ret_20d"] == pytest.approx(expected_sector_ret_20d)
    assert feat.loc[t_idx, "sector_rel_ret_5d"] == pytest.approx(
        expected_sector_ret_5d - expected_bench_ret_5d
    )
    assert feat.loc[t_idx, "sector_rel_ret_20d"] == pytest.approx(
        expected_sector_ret_20d - expected_bench_ret_20d
    )
    assert feat.loc[t_idx, "stock_vs_sector_ret_5d"] == pytest.approx(
        expected_stock_ret_5d - expected_sector_ret_5d
    )
    assert feat.loc[t_idx, "stock_vs_sector_ret_20d"] == pytest.approx(
        expected_stock_ret_20d - expected_sector_ret_20d
    )

    # Anti-leakage: mutate sector_bars at date t and > t -> bitwise identical at t
    sector_mut = sector.copy()
    sector_mut.loc[t_idx:, ["open", "high", "low", "close", "volume"]] = 9999.0
    feat_mut = build_eod_features(bars, bench, market=Market.US, sector_bars=sector_mut)
    np.testing.assert_array_equal(
        feat.loc[feat["date"] == t_date, list(US_SECTOR_FEATURES)].to_numpy(),
        feat_mut.loc[feat_mut["date"] == t_date, list(US_SECTOR_FEATURES)].to_numpy(),
    )

    # TW market never emits US sector columns even when sector_bars are supplied
    feat_tw = build_eod_features(bars, bench, market=Market.TW, sector_bars=sector)
    for col in US_SECTOR_FEATURES:
        assert col not in feat_tw.columns

    # Missing or empty sector_bars -> columns present, cleanly all-NaN
    for sector_arg in (None, pd.DataFrame(columns=["date", "close"])):
        feat_nan = build_eod_features(bars, bench, market=Market.US, sector_bars=sector_arg)
        for col in US_SECTOR_FEATURES:
            assert col in feat_nan.columns
            assert feat_nan[col].isna().all()


def test_cross_sectional_ranks_isolated_per_date() -> None:
    d1, d2 = date(2025, 1, 2), date(2025, 1, 3)
    panel = pd.DataFrame(
        {
            "date": [d1, d1, d1, d2, d2, d2],
            "symbol": ["A", "B", "C", "A", "B", "C"],
            "ret_1d": [0.01, 0.03, 0.02, 0.10, -0.05, 0.00],
        }
    )
    ranked = add_cross_sectional_ranks(panel, ["ret_1d"])
    assert "ret_1d_rank" in ranked.columns
    d1_ranks = ranked.loc[ranked["date"] == d1, "ret_1d_rank"].tolist()
    assert d1_ranks == pytest.approx([1 / 3, 1.0, 2 / 3])

    # Mutate d2 values wildly -> d1 ranks must be identical
    panel_mut = panel.copy()
    panel_mut.loc[panel_mut["date"] == d2, "ret_1d"] = [999.0, -999.0, 0.0]
    ranked_mut = add_cross_sectional_ranks(panel_mut, ["ret_1d"])
    np.testing.assert_array_equal(
        ranked.loc[ranked["date"] == d1, "ret_1d_rank"].to_numpy(),
        ranked_mut.loc[ranked_mut["date"] == d1, "ret_1d_rank"].to_numpy(),
    )



def test_build_forward_labels_exact_math() -> None:
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(7)]
    bars = pd.DataFrame(
        {
            "date": dates,
            "open": [100.0] * 7,
            "high": [105.0] * 7,
            "low": [95.0] * 7,
            "close": [100.0, 102.0, 104.0, 103.0, 105.0, 110.0, 108.0],
            "volume": [1000.0] * 7,
        }
    )
    bench = pd.DataFrame(
        {
            "date": dates,
            "open": [500.0] * 7,
            "high": [510.0] * 7,
            "low": [490.0] * 7,
            "close": [500.0, 515.0, 510.0, 515.0, 520.0, 525.0, 530.0],
            "volume": [5000.0] * 7,
        }
    )

    labels = build_forward_labels(bars, bench)
    assert list(labels["date"]) == dates
    # Row 0: ret_1d = 102/100 - 1 = 0.02; bench_1d = 515/500 - 1 = 0.03 -> alpha = -0.01
    assert labels.loc[0, "ret_1d_fwd"] == pytest.approx(0.02)
    assert labels.loc[0, "bench_ret_1d_fwd"] == pytest.approx(0.03)
    assert labels.loc[0, "alpha_1d_fwd"] == pytest.approx(-0.01)
    assert labels.loc[0, "target_up_1d"] == 1.0
    assert labels.loc[0, "target_alpha_1d"] == 0.0

    # Row 0: ret_5d = 110/100 - 1 = 0.10; bench_5d = 525/500 - 1 = 0.05 -> alpha = 0.05
    assert labels.loc[0, "ret_5d_fwd"] == pytest.approx(0.10)
    assert labels.loc[0, "bench_ret_5d_fwd"] == pytest.approx(0.05)
    assert labels.loc[0, "alpha_5d_fwd"] == pytest.approx(0.05)
    assert labels.loc[0, "target_up_5d"] == 1.0
    assert labels.loc[0, "target_alpha_5d"] == 1.0

    # Tail NaNs
    assert math.isnan(labels.loc[6, "ret_1d_fwd"])
    assert math.isnan(labels.loc[6, "target_up_1d"])
    assert all(math.isnan(labels.loc[i, "ret_5d_fwd"]) for i in range(2, 7))
    assert all(math.isnan(labels.loc[i, "target_alpha_5d"]) for i in range(2, 7))


def test_build_sequence_tensors_shape_and_anti_leakage() -> None:
    bars = _make_bars(80, seed=10)
    bench = _make_bars(80, seed=11, base_price=4000.0)

    dates, x_seq = build_sequence_tensors(bars, seq_len=60, benchmark_bars=bench)
    assert x_seq.dtype == np.float32
    assert x_seq.shape == (20, 60, len(SEQUENCE_FEATURES))
    assert len(dates) == 20
    assert dates[0] == bars.loc[60, "date"]
    assert np.all(np.isfinite(x_seq))

    # Mutate date t=70 close/high/low/volume and all future dates > 70
    t_idx = 70
    t_date = bars.loc[t_idx, "date"]
    bars_mut = bars.copy()
    bars_mut.loc[t_idx, ["high", "low", "close", "volume"]] = [9999.0, 1.0, 8888.0, 9e9]
    bars_mut.loc[t_idx + 1 :, ["open", "high", "low", "close", "volume"]] = 7777.0
    bench_mut = bench.copy()
    bench_mut.loc[t_idx, ["high", "low", "close", "volume"]] = [99999.0, 10.0, 88888.0, 9e9]
    bench_mut.loc[t_idx + 1 :, ["open", "high", "low", "close", "volume"]] = 12345.0

    dates_mut, x_seq_mut = build_sequence_tensors(bars_mut, seq_len=60, benchmark_bars=bench_mut)
    pos = list(dates).index(t_date)
    pos_mut = list(dates_mut).index(t_date)
    np.testing.assert_array_equal(x_seq[pos], x_seq_mut[pos_mut])

    # Short input returns empty array with right shape
    short_dates, short_seq = build_sequence_tensors(
        bars.iloc[:60], seq_len=60, benchmark_bars=bench
    )
    assert len(short_dates) == 0
    assert short_seq.shape == (0, 60, len(SEQUENCE_FEATURES))
    assert short_seq.dtype == np.float32



def test_walk_forward_splitter_expanding_rolling_and_purge_gap() -> None:
    unique_dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(120)]
    # Panel with 2 symbols per date (interleaved)
    panel_dates = np.array(unique_dates * 2, dtype=object)

    splitter = WalkForwardSplitter(
        n_splits=3, min_train_dates=60, val_dates=15, purge_gap=5, expanding=True
    )
    folds = splitter.split(panel_dates)
    assert len(folds) == 3
    assert all(isinstance(f, WalkForwardFold) for f in folds)

    date_to_pos = {d: i for i, d in enumerate(unique_dates)}
    for k, fold in enumerate(folds):
        max_train_pos = max(date_to_pos[d] for d in fold.train_dates)
        min_val_pos = min(date_to_pos[d] for d in fold.val_dates)
        # Strictly >= 5 purged trading dates between train end and val start
        assert (min_val_pos - max_train_pos - 1) >= 5
        # No date overlap between train and val
        assert set(fold.train_dates).isdisjoint(set(fold.val_dates))
        # Panel indices match dates
        assert len(fold.train_idx) == len(fold.train_dates) * 2
        assert len(fold.val_idx) == len(fold.val_dates) * 2
        if k > 0:
            assert len(fold.train_dates) > len(folds[k - 1].train_dates)

    # Rolling mode keeps train window fixed at min_train_dates
    rolling = WalkForwardSplitter(
        n_splits=3, min_train_dates=60, val_dates=15, purge_gap=5, expanding=False
    )
    rolling_folds = rolling.split(panel_dates)
    assert all(len(f.train_dates) == 60 for f in rolling_folds)

    with pytest.raises(ValueError, match="purge_gap"):
        WalkForwardSplitter(n_splits=2, min_train_dates=30, val_dates=10, purge_gap=4)

    with pytest.raises(ValueError, match="enough"):
        WalkForwardSplitter(n_splits=2, min_train_dates=100, val_dates=30, purge_gap=5).split(
            unique_dates
        )


def test_walk_forward_splitter_tail_anchor_uses_most_recent_dates_and_full_history() -> None:
    unique_dates = [date(2022, 1, 3) + timedelta(days=i) for i in range(500)]
    splitter = WalkForwardSplitter(
        n_splits=5, min_train_dates=120, val_dates=20, purge_gap=5, expanding=True
    )
    folds = splitter.split(unique_dates)
    assert len(folds) == 5
    # Last fold must validate through the most recent date (not stall at day 225!)
    assert folds[-1].val_dates[-1] == unique_dates[-1]
    # First fold trains on ~395 days (500 - 5*20 - 5), not just 120
    assert len(folds[0].train_dates) == 395
    assert folds[0].val_dates[0] == unique_dates[400]


def test_fold_scaler_isolation_3d_and_pickle() -> None:
    rng = np.random.default_rng(123)
    x_tab = rng.normal(10.0, 2.0, size=(50, 4))
    x_seq = rng.normal(-5.0, 3.0, size=(50, 10, 3)).astype(np.float32)

    train_idx = np.arange(0, 30)
    val_idx = np.arange(35, 50)

    scaler = FoldScaler(scaler_type="robust")
    with pytest.raises(RuntimeError):
        scaler.transform_tab(x_tab)

    scaler.fit(x_tab[train_idx], x_seq[train_idx])
    tab_val_orig = scaler.transform_tab(x_tab[val_idx])
    seq_val_orig = scaler.transform_seq(x_seq[val_idx])
    assert tab_val_orig.shape == (15, 4)
    assert seq_val_orig.shape == (15, 10, 3)

    # Mutate validation rows wildly and refit on train_idx -> train stats & val transform
    # for an untouched probe must be identical
    x_tab_mut = x_tab.copy()
    x_seq_mut = x_seq.copy()
    x_tab_mut[val_idx] = 1e6
    x_seq_mut[val_idx] = -1e6

    scaler_mut = FoldScaler(scaler_type="robust").fit(x_tab_mut[train_idx], x_seq_mut[train_idx])
    np.testing.assert_array_equal(
        scaler.transform_tab(x_tab[train_idx]),
        scaler_mut.transform_tab(x_tab_mut[train_idx]),
    )
    np.testing.assert_array_equal(
        scaler.transform_seq(x_seq[train_idx]),
        scaler_mut.transform_seq(x_seq_mut[train_idx]),
    )

    # Pickle round-trip
    restored = pickle.loads(pickle.dumps(scaler))
    np.testing.assert_array_equal(tab_val_orig, restored.transform_tab(x_tab[val_idx]))
    np.testing.assert_array_equal(seq_val_orig, restored.transform_seq(x_seq[val_idx]))



@given(
    t_idx=st.integers(min_value=62, max_value=85),
    noise=st.floats(min_value=0.1, max_value=500.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_zero_lookahead_for_any_t_and_mutation(t_idx: int, noise: float) -> None:
    bars = _make_bars(95, seed=77)
    bench = _make_bars(95, seed=88, base_price=3000.0)

    eod_orig = build_eod_features(bars, bench, market=Market.US)
    seq_dates_orig, seq_orig = build_sequence_tensors(bars, seq_len=60, benchmark_bars=bench)

    bars_mut = bars.copy()
    bars_mut.loc[t_idx, ["high", "low", "close", "volume"]] = noise * 10.0
    bars_mut.loc[t_idx + 1 :, ["open", "high", "low", "close", "volume"]] = noise * 20.0
    bench_mut = bench.copy()
    bench_mut.loc[t_idx:, ["open", "high", "low", "close", "volume"]] = noise * 30.0
    # Restore bench open at t_idx? bench open isn't even used, only bench <= t-1 close!

    eod_mut = build_eod_features(bars_mut, bench_mut, market=Market.US)
    seq_dates_mut, seq_mut = build_sequence_tensors(bars_mut, seq_len=60, benchmark_bars=bench_mut)

    np.testing.assert_array_equal(
        eod_orig.loc[t_idx, EOD_BASE_FEATURES].to_numpy(),
        eod_mut.loc[t_idx, EOD_BASE_FEATURES].to_numpy(),
    )
    t_date = bars.loc[t_idx, "date"]
    pos_orig = list(seq_dates_orig).index(t_date)
    pos_mut = list(seq_dates_mut).index(t_date)
    np.testing.assert_array_equal(seq_orig[pos_orig], seq_mut[pos_mut])


def test_empty_inputs_and_standard_scaler() -> None:
    empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    eod_empty = build_eod_features(empty, empty, market=Market.TW)
    assert eod_empty.empty
    for col in EOD_BASE_FEATURES + TW_CHIP_FEATURES:
        assert col in eod_empty.columns

    lbl_empty = build_forward_labels(empty, empty)
    assert lbl_empty.empty
    assert "target_alpha_5d" in lbl_empty.columns

    d_empty, s_empty = build_sequence_tensors(empty, seq_len=60)
    assert len(d_empty) == 0
    assert s_empty.shape == (0, 60, len(SEQUENCE_FEATURES))

    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    std_scaler = FoldScaler(scaler_type="standard").fit(x)
    transformed = std_scaler.transform_tab(x)
    assert transformed.mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-7)

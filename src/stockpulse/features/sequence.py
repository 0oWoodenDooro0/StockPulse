from __future__ import annotations

import numpy as np
import pandas as pd

from stockpulse.features.eod import _normalize_date_df, _safe_div
from stockpulse.features.schema import SEQUENCE_FEATURES


def build_sequence_tensors(
    bars: pd.DataFrame,
    seq_len: int = 60,
    benchmark_bars: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``(dates, X_seq)`` with shape ``(N, seq_len, C)`` in ``float32``.

    For each target date ``t``, the sequence window uses strictly ``[t - seq_len, ..., t - 1]``
    historical EOD bars plus ``open_t / close_{t-1} - 1`` as the ``seq_t_open_gap`` channel.
    """
    n_channels = len(SEQUENCE_FEATURES)
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1")
    if bars.empty or len(bars) <= seq_len:
        return np.empty(0, dtype=object), np.empty((0, seq_len, n_channels), dtype=np.float32)

    df = _normalize_date_df(bars)
    if len(df) <= seq_len:
        return np.empty(0, dtype=object), np.empty((0, seq_len, n_channels), dtype=np.float32)

    close = df["close"].astype(float)
    open_p = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)

    seq_ret_1d = close.pct_change(1)
    seq_hl_range = _safe_div(high - low, close)
    seq_co_ret = _safe_div(close, open_p) - 1.0
    vol_mean20 = vol.rolling(20, min_periods=1).mean()
    seq_vol_z = np.log1p(_safe_div(vol, vol_mean20).clip(lower=0.0).fillna(1.0))

    if benchmark_bars is not None and not benchmark_bars.empty:
        bench = _normalize_date_df(benchmark_bars)
        merged_bench = df[["date"]].merge(bench[["date", "close"]], on="date", how="left")
        bench_close = merged_bench["close"].astype(float).ffill()
        seq_bench_ret_1d = bench_close.pct_change(1)
    else:
        seq_bench_ret_1d = pd.Series(0.0, index=df.index, dtype=float)

    # Strictly causal per-step matrix (rows represent historical days <= t - 1)
    step_matrix = np.column_stack(
        [
            seq_ret_1d.to_numpy(dtype=np.float64),
            seq_hl_range.to_numpy(dtype=np.float64),
            seq_co_ret.to_numpy(dtype=np.float64),
            seq_vol_z.to_numpy(dtype=np.float64),
            seq_bench_ret_1d.to_numpy(dtype=np.float64),
        ]
    )
    step_matrix = np.nan_to_num(step_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    open_arr = open_p.to_numpy(dtype=np.float64)
    close_arr = close.to_numpy(dtype=np.float64)
    date_arr = df["date"].to_numpy(dtype=object)

    n_samples = len(df) - seq_len
    x_seq = np.zeros((n_samples, seq_len, n_channels), dtype=np.float32)
    out_dates = date_arr[seq_len:]

    for idx in range(n_samples):
        t = seq_len + idx
        # Strictly <= t - 1 history
        x_seq[idx, :, :5] = step_matrix[t - seq_len : t].astype(np.float32)
        prev_c = close_arr[t - 1]
        t_open_gap = (open_arr[t] / prev_c - 1.0) if abs(prev_c) > 1e-12 else 0.0
        if not np.isfinite(t_open_gap):
            t_open_gap = 0.0
        x_seq[idx, :, 5] = np.float32(t_open_gap)

    return out_dates, x_seq

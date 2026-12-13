from __future__ import annotations

import numpy as np
import pandas as pd

from stockpulse.features.eod import _normalize_date_df, _safe_div


def _binary_target(series: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(series.isna(), np.nan, np.where(series > 0.0, 1.0, 0.0)),
        index=series.index,
        dtype=float,
    )


def build_forward_labels(
    bars: pd.DataFrame,
    benchmark_bars: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 1d and 5d forward stock returns, benchmark returns, Alpha, and binary targets."""
    cols = [
        "date",
        "ret_1d_fwd",
        "ret_5d_fwd",
        "bench_ret_1d_fwd",
        "bench_ret_5d_fwd",
        "alpha_1d_fwd",
        "alpha_5d_fwd",
        "target_up_1d",
        "target_up_5d",
        "target_alpha_1d",
        "target_alpha_5d",
    ]
    if bars.empty:
        return pd.DataFrame(columns=cols)

    df = _normalize_date_df(bars)
    close = df["close"].astype(float)

    if benchmark_bars.empty:
        bench_close = pd.Series(np.nan, index=df.index, dtype=float)
    else:
        bench = _normalize_date_df(benchmark_bars)
        merged_bench = df[["date"]].merge(bench[["date", "close"]], on="date", how="left")
        bench_close = merged_bench["close"].astype(float)

    ret_1d_fwd = _safe_div(close.shift(-1), close) - 1.0
    ret_5d_fwd = _safe_div(close.shift(-5), close) - 1.0
    bench_ret_1d_fwd = _safe_div(bench_close.shift(-1), bench_close) - 1.0
    bench_ret_5d_fwd = _safe_div(bench_close.shift(-5), bench_close) - 1.0
    alpha_1d_fwd = ret_1d_fwd - bench_ret_1d_fwd
    alpha_5d_fwd = ret_5d_fwd - bench_ret_5d_fwd

    return pd.DataFrame(
        {
            "date": df["date"],
            "ret_1d_fwd": ret_1d_fwd,
            "ret_5d_fwd": ret_5d_fwd,
            "bench_ret_1d_fwd": bench_ret_1d_fwd,
            "bench_ret_5d_fwd": bench_ret_5d_fwd,
            "alpha_1d_fwd": alpha_1d_fwd,
            "alpha_5d_fwd": alpha_5d_fwd,
            "target_up_1d": _binary_target(ret_1d_fwd),
            "target_up_5d": _binary_target(ret_5d_fwd),
            "target_alpha_1d": _binary_target(alpha_1d_fwd),
            "target_alpha_5d": _binary_target(alpha_5d_fwd),
        }
    )

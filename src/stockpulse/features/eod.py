from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from stockpulse.config import Market
from stockpulse.features.schema import (
    EOD_BASE_FEATURES,
    TW_CHIP_FEATURES,
    US_MACRO_FEATURES,
    US_SECTOR_FEATURES,
)


def _normalize_date_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(
        drop=True
    )
    return out


def _safe_div(num: pd.Series, denom: pd.Series) -> pd.Series:
    valid_denom = denom.where(denom.abs() > 1e-12)
    return num / valid_denom


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = _safe_div(avg_gain, avg_loss)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0)).where(
        avg_gain.notna() & avg_loss.notna()
    )


def build_eod_features(
    bars: pd.DataFrame,
    benchmark_bars: pd.DataFrame,
    chips: pd.DataFrame | None = None,
    margin: pd.DataFrame | None = None,
    market: Market = Market.US,
    vix_bars: pd.DataFrame | None = None,
    tnx_bars: pd.DataFrame | None = None,
    sector_bars: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build anti-leakage daily features using strictly ``<= t-1`` EOD data plus ``open_t``.

    Never accesses ``close_t``, ``high_t``, ``low_t``, ``volume_t``, or any date ``> t``.
    For ``Market.US``, always emits ``US_MACRO_FEATURES`` (strictly ``t-1`` ``^VIX`` / ``^TNX``)
    and ``US_SECTOR_FEATURES`` (strictly ``t-1`` sector ETF relative strength).
    """
    if bars.empty:
        cols = [
            "date",
            *EOD_BASE_FEATURES,
            *(TW_CHIP_FEATURES if market is Market.TW else []),
            *(US_MACRO_FEATURES if market is Market.US else []),
            *(US_SECTOR_FEATURES if market is Market.US else []),
        ]
        return pd.DataFrame(columns=cols)

    df = _normalize_date_df(bars)
    bench = (
        _normalize_date_df(benchmark_bars)
        if not benchmark_bars.empty
        else pd.DataFrame(columns=["date", "close"])
    )

    # Strictly t-1 series for stock OHLCV
    prev_close = df["close"].astype(float).shift(1)
    prev_high = df["high"].astype(float).shift(1)
    prev_low = df["low"].astype(float).shift(1)
    prev_vol = df["volume"].astype(float).shift(1)
    open_t = df["open"].astype(float)

    out = pd.DataFrame({"date": df["date"]})
    out["ret_1d"] = prev_close.pct_change(1)
    out["ret_5d"] = prev_close.pct_change(5)
    out["ret_10d"] = prev_close.pct_change(10)
    out["ret_20d"] = prev_close.pct_change(20)

    # ATR-14 normalized by prev_close
    prev_close_lag = prev_close.shift(1)
    tr = pd.concat(
        [
            prev_high - prev_low,
            (prev_high - prev_close_lag).abs(),
            (prev_low - prev_close_lag).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.rolling(14, min_periods=14).mean()
    out["atr_14_pct"] = _safe_div(atr_14, prev_close)

    # SMA ratios
    for window in (5, 20, 60):
        sma = prev_close.rolling(window, min_periods=window).mean()
        out[f"sma_{window}_ratio"] = _safe_div(prev_close, sma) - 1.0

    # RSI-14
    out["rsi_14"] = _compute_rsi(prev_close, period=14)

    # MACD normalized by prev_close
    ema_12 = prev_close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema_26 = prev_close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd_norm = _safe_div(ema_12 - ema_26, prev_close)
    macd_sig = macd_norm.ewm(span=9, min_periods=9, adjust=False).mean()
    out["macd"] = macd_norm
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_norm - macd_sig

    # 20d volume ratio
    vol_sma20 = prev_vol.rolling(20, min_periods=20).mean()
    out["vol_ratio_20d"] = _safe_div(prev_vol, vol_sma20)

    # Benchmark features (strictly t-1)
    merged_bench = df[["date"]].merge(bench[["date", "close"]], on="date", how="left")
    bench_prev_close = merged_bench["close"].astype(float).ffill().shift(1)
    bench_ret_20d = bench_prev_close.pct_change(20)
    out["bench_ret_1d"] = bench_prev_close.pct_change(1)
    out["bench_ret_5d"] = bench_prev_close.pct_change(5)
    out["excess_ret_5d"] = out["ret_5d"] - out["bench_ret_5d"]
    out["bench_vol_20d"] = out["bench_ret_1d"].rolling(20, min_periods=20).std()

    # Open gap (only t open vs t-1 close)
    out["open_gap"] = _safe_div(open_t, prev_close) - 1.0

    # Optional TW chips & margin features (strictly t-1)
    if market is Market.TW:
        if chips is not None and not chips.empty:
            chips_norm = _normalize_date_df(chips)
            merged_chips = df[["date"]].merge(
                chips_norm[["date", "foreign_net", "trust_net", "dealer_net"]],
                on="date",
                how="left",
            )
            f_net = merged_chips["foreign_net"].astype(float).shift(1)
            t_net = merged_chips["trust_net"].astype(float).shift(1)
            d_net = merged_chips["dealer_net"].astype(float).shift(1)
            out["foreign_net_ratio"] = _safe_div(f_net, prev_vol)
            out["trust_net_ratio"] = _safe_div(t_net, prev_vol)
            out["dealer_net_ratio"] = _safe_div(d_net, prev_vol)
            inst_5d = (f_net + t_net + d_net).rolling(5, min_periods=1).sum()
            vol_5d = prev_vol.rolling(5, min_periods=1).sum()
            out["inst_net_5d_ratio"] = _safe_div(inst_5d, vol_5d)
        else:
            for col in (
                "foreign_net_ratio",
                "trust_net_ratio",
                "dealer_net_ratio",
                "inst_net_5d_ratio",
            ):
                out[col] = np.nan

        if margin is not None and not margin.empty:
            margin_norm = _normalize_date_df(margin)
            merged_margin = df[["date"]].merge(
                margin_norm[["date", "margin_balance", "margin_balance_change", "short_balance"]],
                on="date",
                how="left",
            )
            prev_m_bal = merged_margin["margin_balance"].astype(float).shift(1)
            prev_m_chg = merged_margin["margin_balance_change"].astype(float).shift(1)
            prev_s_bal = merged_margin["short_balance"].astype(float).shift(1)
            prior_m_bal = prev_m_bal - prev_m_chg
            out["margin_change_pct"] = _safe_div(prev_m_chg, prior_m_bal.where(prior_m_bal > 0))
            out["short_margin_ratio"] = _safe_div(prev_s_bal, prev_m_bal.where(prev_m_bal > 0))
        else:
            out["margin_change_pct"] = np.nan
            out["short_margin_ratio"] = np.nan

    # US macro regime features: strictly t-1 (forward-filled) ^VIX / ^TNX closes.
    # Never accesses macro date t or any date > t; missing bars yield clean NaN columns.
    if market is Market.US:
        for prefix, macro_bars in (("vix", vix_bars), ("tnx", tnx_bars)):
            if macro_bars is not None and not macro_bars.empty:
                macro_norm = _normalize_date_df(macro_bars)
                merged_macro = df[["date"]].merge(
                    macro_norm[["date", "close"]], on="date", how="left"
                )
                lag1 = merged_macro["close"].astype(float).ffill().shift(1)
            else:
                lag1 = pd.Series(np.nan, index=df.index, dtype=float)
            out[f"{prefix}_close_lag1"] = lag1
            if prefix == "vix":
                out["vix_ret_5d"] = _safe_div(lag1, lag1.shift(5)) - 1.0
            else:
                out["tnx_chg_5d"] = lag1 - lag1.shift(5)

        # US sector ETF relative-strength features: strictly t-1 closes.
        if sector_bars is not None and not sector_bars.empty:
            sector_norm = _normalize_date_df(sector_bars)
            merged_sector = df[["date"]].merge(
                sector_norm[["date", "close"]], on="date", how="left"
            )
            sector_lag1 = merged_sector["close"].astype(float).ffill().shift(1)
            sector_ret_5d = _safe_div(sector_lag1, sector_lag1.shift(5)) - 1.0
            sector_ret_20d = _safe_div(sector_lag1, sector_lag1.shift(20)) - 1.0
            out["sector_ret_5d"] = sector_ret_5d
            out["sector_ret_20d"] = sector_ret_20d
            out["sector_rel_ret_5d"] = sector_ret_5d - out["bench_ret_5d"]
            out["sector_rel_ret_20d"] = sector_ret_20d - bench_ret_20d
            out["stock_vs_sector_ret_5d"] = out["ret_5d"] - sector_ret_5d
            out["stock_vs_sector_ret_20d"] = out["ret_20d"] - sector_ret_20d
        else:
            for col in US_SECTOR_FEATURES:
                out[col] = np.nan

    return out


def add_cross_sectional_ranks(
    panel_df: pd.DataFrame,
    feature_cols: Sequence[str],
    date_col: str = "date",
) -> pd.DataFrame:
    """Add per-date percentile rank columns (``<col>_rank``) strictly within each date."""
    out = panel_df.copy()
    for col in feature_cols:
        if col in out.columns:
            out[f"{col}_rank"] = out.groupby(date_col, sort=False)[col].rank(pct=True)
    return out

from __future__ import annotations

from pydantic import BaseModel, Field

from stockpulse.config import Market, normalize_symbol

EOD_BASE_FEATURES: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "atr_14_pct",
    "sma_5_ratio",
    "sma_20_ratio",
    "sma_60_ratio",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "vol_ratio_20d",
    "bench_ret_1d",
    "bench_ret_5d",
    "excess_ret_5d",
    "bench_vol_20d",
    "open_gap",
]

TW_CHIP_FEATURES: list[str] = [
    "foreign_net_ratio",
    "trust_net_ratio",
    "dealer_net_ratio",
    "inst_net_5d_ratio",
    "margin_change_pct",
    "short_margin_ratio",
]

US_MACRO_FEATURES: tuple[str, ...] = (
    "vix_close_lag1",
    "vix_ret_5d",
    "tnx_close_lag1",
    "tnx_chg_5d",
)

US_SECTOR_FEATURES: tuple[str, ...] = (
    "sector_ret_5d",
    "sector_ret_20d",
    "sector_rel_ret_5d",
    "sector_rel_ret_20d",
    "stock_vs_sector_ret_5d",
    "stock_vs_sector_ret_20d",
)

US_SECTOR_ETF_MAP: dict[str, str] = {
    # Technology (XLK)
    "AAPL": "XLK",
    "MSFT": "XLK",
    "NVDA": "XLK",
    "AVGO": "XLK",
    "CRM": "XLK",
    "AMD": "XLK",
    "ORCL": "XLK",
    "ADBE": "XLK",
    "CSCO": "XLK",
    "INTC": "XLK",
    "QCOM": "XLK",
    "TXN": "XLK",
    "AMAT": "XLK",
    "PLTR": "XLK",
    "QQQ": "XLK",
    # Communication Services (XLC)
    "GOOGL": "XLC",
    "GOOG": "XLC",
    "META": "XLC",
    "NFLX": "XLC",
    # Consumer Discretionary (XLY)
    "AMZN": "XLY",
    "TSLA": "XLY",
    "HD": "XLY",
    # Financials (XLF)
    "BRK-B": "XLF",
    "JPM": "XLF",
    "V": "XLF",
    "MA": "XLF",
    # Health Care (XLV)
    "LLY": "XLV",
    "UNH": "XLV",
    "JNJ": "XLV",
    "ABBV": "XLV",
    "MRK": "XLV",
    # Consumer Staples (XLP)
    "COST": "XLP",
    "PG": "XLP",
    "PEP": "XLP",
    "KO": "XLP",
    # Energy (XLE)
    "XOM": "XLE",
    "CVX": "XLE",
    # Broad S&P 500 ETFs (SPY)
    "VOO": "SPY",
    "SPY": "SPY",
    "IVV": "SPY",
}


def resolve_us_sector_etf(symbol: str) -> str | None:
    """Return the mapped SPDR sector ETF ticker for a US symbol, or ``None`` if unmapped."""
    return US_SECTOR_ETF_MAP.get(normalize_symbol(symbol))

INTRADAY_FEATURES: list[str] = [
    "gap_from_prev_close_pct",
    "change_from_open_pct",
    "intraday_range_position",
    "relative_volume_1h_20d",
]

SEQUENCE_FEATURES: list[str] = [
    "seq_ret_1d",
    "seq_hl_range",
    "seq_co_ret",
    "seq_vol_z",
    "seq_bench_ret_1d",
    "seq_t_open_gap",
]


class FeatureSchema(BaseModel):
    """Versioned feature contract shared between training and inference."""

    eod_features: list[str] = Field(default_factory=lambda: list(EOD_BASE_FEATURES))
    seq_features: list[str] = Field(default_factory=lambda: list(SEQUENCE_FEATURES))
    seq_len: int = Field(default=60, ge=1)
    market: Market


class IntradayConfirmation(BaseModel):
    """Post-open (+1h) confirmation signals separated from EOD training features."""

    gap_from_prev_close_pct: float
    change_from_open_pct: float
    intraday_range_position: float
    relative_volume_1h_20d: float

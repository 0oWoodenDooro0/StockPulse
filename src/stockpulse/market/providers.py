from __future__ import annotations

import io
import logging
import time
from collections.abc import Callable, Iterable
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yfinance as yf

from stockpulse.config import Market, normalize_symbol
from stockpulse.market.models import (
    CHIPS_COLUMNS,
    DAILY_BAR_COLUMNS,
    MARGIN_COLUMNS,
    IntradaySnapshot,
    resolve_us_sector_etf,
)
from stockpulse.storage import StorageBackend

TWSE_MIS_URL = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
logger = logging.getLogger(__name__)


def to_yfinance_ticker(market: Market, symbol: str, exchange: str = "") -> str:
    norm = normalize_symbol(symbol)
    if norm.startswith("^") or "." in norm:
        return norm
    if market is Market.TW:
        suffix = ".TWO" if exchange.strip().upper() == "TPEX" else ".TW"
        return f"{norm}{suffix}"
    return norm


def _with_retry[T](
    fn: Callable[[], T],
    max_retries: int,
    backoff_seconds: float,
) -> T:
    last_exc: Exception | None = None
    attempts = max(1, max_retries)
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts and backoff_seconds > 0:
                time.sleep(backoff_seconds * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _standardize_daily_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=DAILY_BAR_COLUMNS)
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    rename_map = {
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    }
    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df.index).date
    df = df[DAILY_BAR_COLUMNS].dropna(subset=["open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    return df


def _to_decimal(val: object) -> Decimal:
    return Decimal(str(val))


def _pct_change(current: Decimal, base: Decimal) -> Decimal:
    if base == Decimal("0"):
        return Decimal("0")
    return (current - base) / base


def _fetch_yfinance_daily_history(
    yf_module: Any,
    market: Market,
    symbol: str,
    start: date,
    end: date,
    exchange: str,
    max_retries: int,
    backoff_seconds: float,
) -> pd.DataFrame:
    ticker_str = to_yfinance_ticker(market, symbol, exchange=exchange)
    end_exclusive = end + timedelta(days=1)

    def _fetch() -> pd.DataFrame:
        return yf_module.Ticker(ticker_str).history(
            start=start.isoformat(),
            end=end_exclusive.isoformat(),
            interval="1d",
            auto_adjust=True,
        )

    raw = _with_retry(_fetch, max_retries, backoff_seconds)
    return _standardize_daily_frame(raw)


def _select_post_open_1h_bars(intraday_raw: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Restrict intraday bars strictly to the 1-hour regular post-open window."""
    tz = ZoneInfo(market.timezone_name)
    df = intraday_raw.copy()
    idx = pd.to_datetime(df.index)
    idx = idx.tz_localize(tz) if idx.tz is None else idx.tz_convert(tz)
    df.index = idx
    df = df.sort_index()

    latest_date = df.index[-1].date()
    session_bars = df[df.index.date == latest_date]
    open_hour, open_minute = (9, 0) if market is Market.TW else (9, 30)
    regular_open = datetime(
        latest_date.year, latest_date.month, latest_date.day, open_hour, open_minute, tzinfo=tz
    )
    window_end = regular_open + timedelta(hours=1)

    window_bars = session_bars[
        (session_bars.index >= regular_open) & (session_bars.index < window_end)
    ]
    if window_bars.empty:
        window_bars = session_bars[
            (session_bars.index >= regular_open) & (session_bars.index <= window_end)
        ]
    if window_bars.empty:
        first_ts = session_bars.index[0].to_pydatetime()
        window_bars = session_bars[
            (session_bars.index >= first_ts) & (session_bars.index < first_ts + timedelta(hours=1))
        ]
    return window_bars


def _build_yfinance_intraday_snapshot(
    yf_module: Any,
    market: Market,
    symbol: str,
    ticker_str: str,
    max_retries: int,
    backoff_seconds: float,
    expected_date: date | None = None,
) -> IntradaySnapshot:
    def _fetch() -> tuple[pd.DataFrame, pd.DataFrame]:
        ticker = yf_module.Ticker(ticker_str)
        daily = ticker.history(period="5d", interval="1d", auto_adjust=False)
        intraday = ticker.history(period="1d", interval="5m", auto_adjust=False)
        return daily, intraday

    daily_raw, intraday_raw = _with_retry(_fetch, max_retries, backoff_seconds)
    daily = _standardize_daily_frame(daily_raw)
    if intraday_raw is None or intraday_raw.empty:
        raise ValueError(f"No intraday data available for {ticker_str}")

    window_bars = _select_post_open_1h_bars(intraday_raw, market)

    open_price = _to_decimal(window_bars["Open"].iloc[0])
    price_1h = _to_decimal(window_bars["Close"].iloc[-1])
    high_1h = _to_decimal(window_bars["High"].max())
    low_1h = _to_decimal(window_bars["Low"].min())
    volume_1h = int(window_bars["Volume"].fillna(0).sum())

    last_ts = window_bars.index[-1]
    as_of = last_ts.to_pydatetime() if hasattr(last_ts, "to_pydatetime") else datetime.now()
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=ZoneInfo(market.timezone_name))

    if expected_date is not None and as_of.date() != expected_date:
        raise ValueError(
            f"Stale intraday snapshot for {ticker_str}: got {as_of.date().isoformat()}, "
            f"expected {expected_date.isoformat()}"
        )
    if len(window_bars) < 2:
        logger.warning(
            "Incomplete 1h intraday bar window for %s (bars=%d, as_of=%s)",
            ticker_str,
            len(window_bars),
            as_of.isoformat(),
        )

    today_date = as_of.date()
    prev_rows = daily[daily["date"] < today_date]
    if not prev_rows.empty:
        prev_close = _to_decimal(prev_rows.iloc[-1]["close"])
    elif not daily.empty:
        prev_close = _to_decimal(daily.iloc[-1]["close"])
    else:
        prev_close = open_price

    return IntradaySnapshot(
        market=market,
        symbol=normalize_symbol(symbol),
        as_of=as_of,
        prev_close=prev_close,
        open_price=open_price,
        price_1h=price_1h,
        high_1h=high_1h,
        low_1h=low_1h,
        volume_1h=volume_1h,
        gap_from_prev_close_pct=_pct_change(open_price, prev_close),
        change_from_open_pct=_pct_change(price_1h, open_price),
        source="yfinance",
    )


@runtime_checkable
class MarketDataProvider(Protocol):
    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = ""
    ) -> pd.DataFrame: ...

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "", expected_date: date | None = None
    ) -> IntradaySnapshot: ...


class USMarketProvider:
    """US market daily and 1h post-open data provider via yfinance."""

    def __init__(
        self,
        yf_module: Any | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        self._yf = yf_module or yf
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = ""
    ) -> pd.DataFrame:
        return _fetch_yfinance_daily_history(
            yf_module=self._yf,
            market=Market.US,
            symbol=symbol,
            start=start,
            end=end,
            exchange=exchange,
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
        )

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "", expected_date: date | None = None
    ) -> IntradaySnapshot:
        ticker_str = to_yfinance_ticker(Market.US, symbol, exchange=exchange)
        return _build_yfinance_intraday_snapshot(
            yf_module=self._yf,
            market=Market.US,
            symbol=symbol,
            ticker_str=ticker_str,
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
            expected_date=expected_date,
        )


class TWMarketProvider:
    """TW market data provider combining yfinance daily, TWSE/TPEx MIS quote, and FinMind chips."""

    def __init__(
        self,
        yf_module: Any | None = None,
        http_client: httpx.Client | None = None,
        finmind_token: str = "",
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        self._yf = yf_module or yf
        self._http = http_client or httpx.Client(timeout=15.0)
        self._finmind_token = finmind_token
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds

    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = "TWSE"
    ) -> pd.DataFrame:
        return _fetch_yfinance_daily_history(
            yf_module=self._yf,
            market=Market.TW,
            symbol=symbol,
            start=start,
            end=end,
            exchange=exchange,
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
        )

    def _parse_twse_price(self, entry: dict[str, Any], *keys: str) -> Decimal | None:
        for key in keys:
            raw = str(entry.get(key, "")).strip()
            if not raw or raw == "-":
                continue
            if "_" in raw:
                raw = raw.split("_")[0]
            try:
                val = Decimal(raw)
                if val > Decimal("0"):
                    return val
            except Exception:
                continue
        return None

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "TWSE", expected_date: date | None = None
    ) -> IntradaySnapshot:
        norm_symbol = normalize_symbol(symbol)
        if not norm_symbol.startswith("^"):
            prefix = "otc" if exchange.strip().upper() == "TPEX" else "tse"
            ex_ch = f"{prefix}_{norm_symbol}.tw"
            try:
                snap = self._fetch_twse_mis_snapshot(
                    norm_symbol, ex_ch, expected_date=expected_date
                )
                if snap is not None:
                    return snap
            except Exception:
                pass

        ticker_str = to_yfinance_ticker(Market.TW, norm_symbol, exchange=exchange)
        return _build_yfinance_intraday_snapshot(
            yf_module=self._yf,
            market=Market.TW,
            symbol=norm_symbol,
            ticker_str=ticker_str,
            max_retries=self._max_retries,
            backoff_seconds=self._backoff_seconds,
            expected_date=expected_date,
        )

    def _fetch_twse_mis_snapshot(
        self, symbol: str, ex_ch: str, expected_date: date | None = None
    ) -> IntradaySnapshot | None:
        def _req() -> dict[str, Any]:
            resp = self._http.get(TWSE_MIS_URL, params={"ex_ch": ex_ch, "json": "1"})
            resp.raise_for_status()
            return dict(resp.json())

        payload = _with_retry(_req, self._max_retries, self._backoff_seconds)
        entries = payload.get("msgArray") or []
        if not entries:
            return None
        entry = entries[0]

        prev_close = self._parse_twse_price(entry, "y")
        open_price = self._parse_twse_price(entry, "o")
        price_1h = self._parse_twse_price(entry, "z", "b", "a")
        high_1h = self._parse_twse_price(entry, "h") or price_1h
        low_1h = self._parse_twse_price(entry, "l") or price_1h
        if prev_close is None or open_price is None or price_1h is None:
            return None
        assert high_1h is not None and low_1h is not None

        # TWSE MIS `v` is cumulative volume in lots (1000 shares); normalize to shares (股).
        vol_raw = str(entry.get("v", "0")).strip()
        volume_1h = (int(vol_raw) * 1000) if vol_raw.isdigit() else 0

        d_str = str(entry.get("d", "")).strip()
        t_str = str(entry.get("t", "10:00:00")).strip()
        tz = ZoneInfo(Market.TW.timezone_name)
        target_date = expected_date or datetime.now(tz=tz).date()
        if len(d_str) != 8 or ":" not in t_str:
            return None
        as_of = datetime.strptime(f"{d_str} {t_str}", "%Y%m%d %H:%M:%S").replace(tzinfo=tz)
        if as_of.date() != target_date:
            return None

        return IntradaySnapshot(
            market=Market.TW,
            symbol=symbol,
            as_of=as_of,
            prev_close=prev_close,
            open_price=open_price,
            price_1h=price_1h,
            high_1h=high_1h,
            low_1h=low_1h,
            volume_1h=volume_1h,
            gap_from_prev_close_pct=_pct_change(open_price, prev_close),
            change_from_open_pct=_pct_change(price_1h, open_price),
            source="twse_mis",
        )

    def _query_finmind(
        self, dataset: str, symbol: str, start: date, end: date
    ) -> list[dict[str, Any]]:
        norm_symbol = normalize_symbol(symbol)
        params: dict[str, str] = {
            "dataset": dataset,
            "data_id": norm_symbol,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        if self._finmind_token:
            params["token"] = self._finmind_token

        def _req() -> dict[str, Any]:
            resp = self._http.get(FINMIND_URL, params=params)
            resp.raise_for_status()
            return dict(resp.json())

        payload = _with_retry(_req, self._max_retries, self._backoff_seconds)
        return list(payload.get("data") or [])

    def fetch_institutional_chips(
        self, symbol: str, start: date, end: date
    ) -> pd.DataFrame:
        """Fetch TW institutional investor net buy/sell (foreign, trust, dealer) via FinMind."""
        rows = self._query_finmind("TaiwanStockInstitutionalInvestorsBuySell", symbol, start, end)
        if not rows:
            return pd.DataFrame(columns=CHIPS_COLUMNS)

        by_date: dict[str, dict[str, int]] = {}
        for row in rows:
            d = str(row["date"])
            bucket = by_date.setdefault(d, {"foreign_net": 0, "trust_net": 0, "dealer_net": 0})
            net = int(row.get("buy", 0)) - int(row.get("sell", 0))
            investor = str(row.get("name", ""))
            if investor.startswith("Foreign"):
                bucket["foreign_net"] += net
            elif investor.startswith("Investment_Trust"):
                bucket["trust_net"] += net
            elif investor.startswith("Dealer"):
                bucket["dealer_net"] += net

        records = [
            {"date": date.fromisoformat(d), **vals} for d, vals in sorted(by_date.items())
        ]
        return pd.DataFrame(records, columns=CHIPS_COLUMNS)

    def fetch_margin_balance(self, symbol: str, start: date, end: date) -> pd.DataFrame:
        """Fetch TW margin purchase and short sale balances via FinMind (denominated in lots / 張).

        Missing balances or first-row changes without yesterday's balance are preserved as NaN
        rather than silently coerced to 0 so downstream feature engineering handles missingness.
        """
        rows = self._query_finmind("TaiwanStockMarginPurchaseShortSale", symbol, start, end)
        if not rows:
            return pd.DataFrame(columns=MARGIN_COLUMNS)

        def _opt_float(val: object) -> float:
            if val is None or val == "":
                return float("nan")
            return float(val)

        records: list[dict[str, object]] = []
        for row in rows:
            margin_today = _opt_float(row.get("MarginPurchaseTodayBalance"))
            short_today = _opt_float(row.get("ShortSaleTodayBalance"))
            margin_yest = _opt_float(row.get("MarginPurchaseYesterdayBalance"))
            short_yest = _opt_float(row.get("ShortSaleYesterdayBalance"))
            records.append(
                {
                    "date": date.fromisoformat(str(row["date"])),
                    "margin_balance": margin_today,
                    "margin_balance_change": (
                        margin_today - margin_yest
                        if pd.notna(margin_today) and pd.notna(margin_yest)
                        else float("nan")
                    ),
                    "short_balance": short_today,
                    "short_balance_change": (
                        short_today - short_yest
                        if pd.notna(short_today) and pd.notna(short_yest)
                        else float("nan")
                    ),
                }
            )

        df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
        if df["margin_balance_change"].isna().any():
            fallback_margin = df["margin_balance"].diff()
            df["margin_balance_change"] = df["margin_balance_change"].fillna(fallback_margin)
        if df["short_balance_change"].isna().any():
            fallback_short = df["short_balance"].diff()
            df["short_balance_change"] = df["short_balance_change"].fillna(fallback_short)
        return df[MARGIN_COLUMNS]


class CachedMarketDataProvider:
    """Date-range storage cache wrapping any MarketDataProvider."""

    def __init__(
        self,
        provider: MarketDataProvider,
        storage: StorageBackend,
        market: Market,
    ) -> None:
        self._provider = provider
        self._storage = storage
        self._market = market

    def _cache_key(self, symbol: str, start: date, end: date) -> str:
        safe_sym = normalize_symbol(symbol).replace("^", "IDX_")
        return (
            f".data/cache/{self._market.value.lower()}/"
            f"{safe_sym}_{start.isoformat()}_{end.isoformat()}.csv"
        )

    def fetch_daily_history(
        self, symbol: str, start: date, end: date, exchange: str = ""
    ) -> pd.DataFrame:
        key = self._cache_key(symbol, start, end)
        if self._storage.exists(key):
            df = pd.read_csv(io.StringIO(self._storage.read_text(key)))
            df["date"] = pd.to_datetime(df["date"]).dt.date
            return df[DAILY_BAR_COLUMNS]

        df = self._provider.fetch_daily_history(symbol, start, end, exchange=exchange)
        if not df.empty:
            self._storage.write_text(key, df.to_csv(index=False))
        return df

    def fetch_intraday_snapshot(
        self, symbol: str, exchange: str = "", expected_date: date | None = None
    ) -> IntradaySnapshot:
        # Intraday 1h snapshots are live observations and are never served stale from cache.
        return self._provider.fetch_intraday_snapshot(
            symbol, exchange=exchange, expected_date=expected_date
        )


def fetch_us_auxiliary_bars(
    provider: MarketDataProvider,
    symbols: Iterable[str],
    start_date: date,
    end_date: date,
    *,
    warn_fn: Callable[[str], Any] | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict[str, pd.DataFrame]]:
    """Fetch US macro (^VIX, ^TNX) and mapped SPDR sector ETF daily bars.

    Degrades gracefully per ticker on provider failures so training and serving
    remain consistent even when an individual auxiliary series is unavailable.
    """

    def _emit_warn(msg: str) -> None:
        if warn_fn is not None:
            warn_fn(msg)
        else:
            logger.warning("%s", msg)

    def _fetch_optional(ticker: str, label: str) -> pd.DataFrame | None:
        try:
            df = provider.fetch_daily_history(ticker, start_date, end_date)
            return None if df.empty else df
        except Exception as exc:
            _emit_warn(f"Failed to fetch {label} daily history: {exc}")
            return None

    vix_bars = _fetch_optional("^VIX", "^VIX")
    tnx_bars = _fetch_optional("^TNX", "^TNX")

    sector_bars_by_etf: dict[str, pd.DataFrame] = {}
    required_etfs = sorted(
        {etf for sym in symbols if (etf := resolve_us_sector_etf(sym)) is not None}
    )
    for etf in required_etfs:
        etf_df = _fetch_optional(etf, f"US sector ETF {etf}")
        if etf_df is not None:
            sector_bars_by_etf[etf] = etf_df

    return vix_bars, tnx_bars, sector_bars_by_etf

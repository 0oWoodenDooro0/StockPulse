from __future__ import annotations

from stockpulse.config import Market, WatchlistConfig, normalize_symbol

TW_CORE_UNIVERSE: tuple[str, ...] = (
    "2330",
    "2317",
    "2454",
    "2308",
    "2382",
    "2881",
    "2882",
    "2891",
    "2886",
    "2884",
    "2303",
    "3711",
    "2412",
    "1301",
    "1303",
    "2002",
    "1216",
    "2207",
    "3008",
    "3034",
    "2357",
    "2379",
    "3231",
    "2345",
    "6669",
    "3661",
    "2603",
    "2609",
    "2615",
    "5880",
    "2885",
    "2892",
    "2395",
    "3045",
    "4904",
)

US_CORE_UNIVERSE: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "BRK-B",
    "LLY",
    "JPM",
    "V",
    "UNH",
    "XOM",
    "MA",
    "COST",
    "HD",
    "PG",
    "JNJ",
    "ABBV",
    "NFLX",
    "CRM",
    "AMD",
    "ORCL",
    "ADBE",
    "PEP",
    "KO",
    "MRK",
    "CVX",
    "CSCO",
    "INTC",
    "QCOM",
    "TXN",
    "AMAT",
    "PLTR",
)


def build_training_universe(
    market: Market,
    watchlist: WatchlistConfig | None = None,
) -> list[str]:
    """Merge and deduplicate the market core universe with an optional user watchlist."""
    core = TW_CORE_UNIVERSE if market is Market.TW else US_CORE_UNIVERSE
    merged: list[str] = []
    seen: set[str] = set()

    for sym in core:
        norm = normalize_symbol(sym)
        if norm not in seen:
            seen.add(norm)
            merged.append(norm)

    if watchlist is not None:
        market_wl = watchlist.for_market(market)
        for item in market_wl.symbols:
            norm = normalize_symbol(item.symbol)
            if norm not in seen:
                seen.add(norm)
                merged.append(norm)

    return merged

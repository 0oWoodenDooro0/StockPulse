from __future__ import annotations

from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from stockpulse.config import (
    PORTFOLIO_KEY,
    RISK_KEY,
    WATCHLIST_KEY,
    AppSettings,
    Market,
    PortfolioConfig,
    RiskConfig,
    WatchlistConfig,
    WatchlistItem,
    load_portfolio,
    load_watchlist,
    normalize_symbol,
    save_portfolio,
    save_risk_config,
    save_watchlist,
)
from stockpulse.market import TradingCalendar
from stockpulse.risk import apply_buy, apply_sell
from stockpulse.storage import GcsStorage, LocalStorage, StorageBackend, sync_storage

app = typer.Typer(
    name="stockcli",
    help="StockPulse CLI: TW/US short-swing prediction and post-open Gemini advisory.",
    no_args_is_help=True,
)
watchlist_app = typer.Typer(help="Manage TW/US watchlist symbols.")
portfolio_app = typer.Typer(help="Manage equity holdings and moving average cost basis.")
market_app = typer.Typer(help="Inspect TW/US trading calendar and post-open run windows.")
sync_app = typer.Typer(help="Sync local configs/artifacts with Google Cloud Storage.")

app.add_typer(watchlist_app, name="watchlist")
app.add_typer(portfolio_app, name="portfolio")
app.add_typer(market_app, name="market")
app.add_typer(sync_app, name="sync")

console = Console()


def _settings() -> AppSettings:
    return AppSettings()


def _storage() -> StorageBackend:
    return _settings().build_storage()


def _parse_market(value: str) -> Market:
    try:
        return Market(value.strip().upper())
    except ValueError as exc:
        raise typer.BadParameter("Market must be 'TW' or 'US'") from exc


def _parse_decimal(name: str, value: str) -> Decimal:
    try:
        parsed = Decimal(value.strip())
    except InvalidOperation as exc:
        raise typer.BadParameter(f"{name} must be a valid decimal number: {value!r}") from exc
    if not parsed.is_finite():
        raise typer.BadParameter(f"{name} must be a finite decimal number: {value!r}")
    return parsed


def _fmt_dec(val: Decimal) -> str:
    return format(val.normalize() if val != 0 else Decimal("0"), "f")


@app.command("init")
def init_configs(
    force: bool = typer.Option(False, "--force", help="Overwrite existing config files."),
) -> None:
    """Initialize starter watchlist, portfolio, and risk YAML config files."""
    storage = _storage()
    created: list[str] = []

    if force or not storage.exists(WATCHLIST_KEY):
        save_watchlist(
            storage,
            WatchlistConfig.from_symbols(tw=["2330", "2317", "0050"], us=["NVDA", "AAPL", "MSFT"]),
        )
        created.append(WATCHLIST_KEY)

    if force or not storage.exists(PORTFOLIO_KEY):
        save_portfolio(storage, PortfolioConfig())
        created.append(PORTFOLIO_KEY)

    if force or not storage.exists(RISK_KEY):
        save_risk_config(storage, RiskConfig())
        created.append(RISK_KEY)

    if created:
        console.print(f"[green]Initialized:[/green] {', '.join(created)}")
    else:
        console.print("All config files already exist. Use --force to overwrite.")


@watchlist_app.command("list")
def watchlist_list() -> None:
    """List all configured TW and US watchlist symbols."""
    cfg = load_watchlist(_storage())
    table = Table(title="StockPulse Watchlist")
    table.add_column("Market")
    table.add_column("Symbol")
    table.add_column("Name")
    table.add_column("Exchange")

    for market in (Market.TW, Market.US):
        for item in cfg.for_market(market).symbols:
            table.add_row(market.value, item.symbol, item.name, item.exchange)

    console.print(table)


@watchlist_app.command("add")
def watchlist_add(
    market: str = typer.Argument(..., help="TW or US"),
    symbol: str = typer.Argument(..., help="Ticker symbol (e.g. 2330, NVDA)"),
    name: str = typer.Option("", "--name", help="Display name"),
    exchange: str = typer.Option("", "--exchange", help="TWSE or TPEX for TW symbols"),
) -> None:
    """Add a symbol to the TW or US watchlist."""
    mkt = _parse_market(market)
    storage = _storage()
    cfg = load_watchlist(storage)
    mkt_wl = cfg.for_market(mkt)
    norm_sym = normalize_symbol(symbol)
    default_ex = exchange.strip().upper() or ("TWSE" if mkt is Market.TW else "")
    mkt_wl.symbols = [s for s in mkt_wl.symbols if s.symbol != norm_sym]
    mkt_wl.symbols.append(WatchlistItem(symbol=norm_sym, name=name.strip(), exchange=default_ex))
    save_watchlist(storage, cfg)
    console.print(f"[green]Added[/green] {mkt.value}:{norm_sym}")


@watchlist_app.command("remove")
def watchlist_remove(
    market: str = typer.Argument(..., help="TW or US"),
    symbol: str = typer.Argument(..., help="Ticker symbol to remove"),
) -> None:
    """Remove a symbol from the TW or US watchlist."""
    mkt = _parse_market(market)
    storage = _storage()
    cfg = load_watchlist(storage)
    mkt_wl = cfg.for_market(mkt)
    norm_sym = normalize_symbol(symbol)
    before = len(mkt_wl.symbols)
    mkt_wl.symbols = [s for s in mkt_wl.symbols if s.symbol != norm_sym]
    if len(mkt_wl.symbols) == before:
        console.print(f"[yellow]Not found:[/yellow] {mkt.value}:{norm_sym}")
        raise typer.Exit(code=1)
    save_watchlist(storage, cfg)
    console.print(f"[green]Removed[/green] {mkt.value}:{norm_sym}")


@portfolio_app.command("show")
def portfolio_show() -> None:
    """Display active holdings and moving weighted average cost."""
    pf = load_portfolio(_storage())
    if not pf.holdings:
        console.print("Portfolio is currently empty.")
        return

    table = Table(title="StockPulse Portfolio")
    table.add_column("Market")
    table.add_column("Symbol")
    table.add_column("Name")
    table.add_column("Shares", justify="right")
    table.add_column("Avg Cost", justify="right")
    table.add_column("Total Cost", justify="right")
    table.add_column("Currency")

    for h in pf.holdings:
        table.add_row(
            h.market.value,
            h.symbol,
            h.name,
            _fmt_dec(h.shares),
            _fmt_dec(h.avg_cost.quantize(Decimal("0.0001"))),
            _fmt_dec(h.total_cost.quantize(Decimal("0.01"))),
            h.currency,
        )
    console.print(table)


@portfolio_app.command("buy")
def portfolio_buy(
    market: str = typer.Argument(..., help="TW or US"),
    symbol: str = typer.Argument(..., help="Ticker symbol"),
    shares: str = typer.Argument(..., help="Number of shares (股)"),
    price: str = typer.Argument(..., help="Execution price per share"),
    fee: str = typer.Option("0", "--fee", help="Commission/fees"),
    name: str = typer.Option("", "--name", help="Display name"),
) -> None:
    """Record a long equity buy and update moving weighted average cost."""
    mkt = _parse_market(market)
    storage = _storage()
    pf = load_portfolio(storage)
    try:
        updated_pf, holding = apply_buy(
            pf,
            market=mkt,
            symbol=symbol,
            shares=_parse_decimal("shares", shares),
            price=_parse_decimal("price", price),
            fee=_parse_decimal("fee", fee),
            name=name,
        )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    save_portfolio(storage, updated_pf)
    console.print(
        f"[green]BUY recorded[/green] {holding.market.value}:{holding.symbol} | "
        f"shares={_fmt_dec(holding.shares)} avg_cost={_fmt_dec(holding.avg_cost)}"
    )


@portfolio_app.command("sell")
def portfolio_sell(
    market: str = typer.Argument(..., help="TW or US"),
    symbol: str = typer.Argument(..., help="Ticker symbol"),
    shares: str = typer.Argument(..., help="Number of shares to sell (股)"),
    price: str = typer.Argument(..., help="Execution price per share"),
    fee: str = typer.Option("0", "--fee", help="Commission + tax"),
) -> None:
    """Record a long-only equity sell and report realized PnL."""
    mkt = _parse_market(market)
    storage = _storage()
    pf = load_portfolio(storage)
    try:
        updated_pf, res = apply_sell(
            pf,
            market=mkt,
            symbol=symbol,
            shares=_parse_decimal("shares", shares),
            price=_parse_decimal("price", price),
            fee=_parse_decimal("fee", fee),
        )
    except ValueError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    save_portfolio(storage, updated_pf)
    rem = _fmt_dec(res.holding.shares) if res.holding else "0 (exited)"
    console.print(
        f"[green]SELL recorded[/green] {mkt.value}:{normalize_symbol(symbol)} | "
        f"remaining={rem} realized_pnl={_fmt_dec(res.realized_pnl)}"
    )


@market_app.command("status")
def market_status(
    on_date: str | None = typer.Option(None, "--date", help="ISO date YYYY-MM-DD (default today)"),
) -> None:
    """Check whether TW/US markets are open and show +1h post-open run times."""
    target_date = date.fromisoformat(on_date) if on_date else date.today()
    cal = TradingCalendar()

    table = Table(title=f"Market Schedule ({target_date.isoformat()})")
    table.add_column("Market")
    table.add_column("Status")
    table.add_column("Post-Open (Local)")
    table.add_column("Post-Open (Asia/Taipei)")

    for mkt in (Market.TW, Market.US):
        info = cal.session_info(mkt, target_date)
        if not info.is_trading_day:
            table.add_row(mkt.value, "CLOSED", "-", "-")
        else:
            assert info.post_open_run_local is not None
            assert info.post_open_run_taipei is not None
            table.add_row(
                mkt.value,
                "OPEN",
                info.post_open_run_local.strftime("%Y-%m-%d %H:%M %Z"),
                info.post_open_run_taipei.strftime("%Y-%m-%d %H:%M %Z"),
            )
    console.print(table)


def _sync_backends(direction: Literal["push", "pull"]) -> None:
    cfg = _settings()
    if not cfg.gcs_bucket:
        console.print("[red]Error:[/red] STOCKPULSE_GCS_BUCKET is not configured.")
        raise typer.Exit(code=1)
    local = LocalStorage(cfg.workspace_root)
    remote = GcsStorage(bucket_name=cfg.gcs_bucket, prefix=cfg.gcs_prefix)
    keys = [WATCHLIST_KEY, PORTFOLIO_KEY, RISK_KEY]
    if direction == "push":
        synced = sync_storage(local, remote, keys)
        console.print(f"[green]Pushed to GCS:[/green] {synced}")
    else:
        synced = sync_storage(remote, local, keys)
        console.print(f"[green]Pulled from GCS:[/green] {synced}")


@sync_app.command("push")
def sync_push() -> None:
    """Push local config YAML files to configured GCS bucket."""
    _sync_backends("push")


@sync_app.command("pull")
def sync_pull() -> None:
    """Pull config YAML files from configured GCS bucket to local workspace."""
    _sync_backends("pull")

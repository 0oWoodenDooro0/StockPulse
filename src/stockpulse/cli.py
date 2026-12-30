from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from datetime import date, datetime
from decimal import Decimal

import typer
from rich.console import Console
from rich.table import Table

from stockpulse.backtest import BacktestRunner
from stockpulse.config import AppSettings, dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.journal import IntradayJournal
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import FugleRestClient, FugleStreamClient
from stockpulse.notify import DiscordNotifier
from stockpulse.risk.engine import IntradayRiskEngine
from stockpulse.runner import run_scan, run_watch
from stockpulse.scheduler import run_serve

app = typer.Typer(
    name="stockcli",
    help="StockPulse CLI: Taiwan (XTAI) Auction Market & Orderflow intraday engine.",
    no_args_is_help=True,
)
market_app = typer.Typer(
    name="market",
    help="Taiwan (XTAI) market calendar and session phase inspection.",
    no_args_is_help=True,
)
app.add_typer(market_app, name="market")

console = Console()


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Prevent httpx/httpcore INFO logs from emitting raw Discord webhook URLs/tokens.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _resolve_symbols(raw_symbols: list[str] | None, settings: AppSettings) -> list[str]:
    source = raw_symbols if raw_symbols else settings.symbol_list
    return dedupe_tw_symbols(source)


def _require_api_key(settings: AppSettings) -> None:
    if not settings.fugle_api_key.strip():
        typer.echo(
            "Error: STOCKPULSE_FUGLE_API_KEY is not set. "
            "Configure it in .env or environment variables.",
            err=True,
        )
        raise typer.Exit(code=1)


def _parse_iso_date(label: str, raw: str) -> date:
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        typer.echo(f"Error: Invalid {label} date {raw!r}. Expected YYYY-MM-DD.", err=True)
        raise typer.Exit(code=1) from exc


@market_app.command("status")
def market_status() -> None:
    """Display current XTAI trading date, session phase, and previous trading day."""
    settings = AppSettings()
    calendar = TWSessionCalendar()
    now_tw = datetime.now(TAIPEI_TZ)
    today = now_tw.date()
    is_trading = calendar.is_trading_day(today)
    phase = calendar.session_phase(now_tw)
    prev_day = calendar.previous_trading_day(today)
    next_win = calendar.next_session_window(
        now_tw,
        pre_market_lead_minutes=settings.pre_market_lead_minutes,
        post_close_grace_minutes=settings.post_close_grace_minutes,
    )

    table = Table(title="XTAI Market Status (Asia/Taipei)")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row("Local Time", now_tw.strftime("%Y-%m-%d %H:%M:%S %Z"))
    table.add_row("XTAI Date", today.isoformat())
    table.add_row("Is Trading Day", "YES" if is_trading else "NO")
    table.add_row("Session Phase", phase.value)
    table.add_row("Previous Trading Day", prev_day.isoformat())
    table.add_row(
        "Next Session Start",
        next_win.pre_market_start.strftime("%Y-%m-%d %H:%M:%S %Z"),
    )
    console.print(table)


@app.command("scan")
def scan(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="Optional TW tickers to scan (defaults to STOCKPULSE_SYMBOLS).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip outbound Discord HTTP posts."),
    notify: bool = typer.Option(False, "--notify", help="Send summary embed to Discord."),
) -> None:
    """Run a throttled REST Auction Market snapshot scan across Taiwan symbols."""
    _configure_logging()
    settings = AppSettings()
    try:
        target_symbols = _resolve_symbols(symbols, settings)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not target_symbols:
        typer.echo("Error: At least one Taiwan symbol is required.", err=True)
        raise typer.Exit(code=1)
    _require_api_key(settings)

    calendar = TWSessionCalendar()
    notifier = DiscordNotifier(settings.discord_webhook_url) if notify else None
    cache_dir = settings.data_dir / "cache"

    with FugleRestClient(
        settings.fugle_api_key,
        rpm=settings.fugle_rest_rpm,
        cache_dir=cache_dir,
    ) as rest_client:
        rows = run_scan(
            target_symbols,
            settings=settings,
            rest_client=rest_client,
            calendar=calendar,
            notifier=notifier,
            dry_run=dry_run,
        )

    table = Table(title=f"StockPulse Scan ({len(rows)} symbols)")
    table.add_column("Symbol", style="cyan")
    table.add_column("Name")
    table.add_column("Prior VAL/POC/VAH")
    table.add_column("Last", justify="right")
    table.add_column("State")
    table.add_column("LVNs")
    table.add_column("CVD", justify="right")
    table.add_column("Mode")
    for row in rows:
        if row.degraded_reason:
            table.add_row(
                row.symbol,
                row.name,
                "-",
                "-",
                f"DEGRADED: {row.degraded_reason}",
                "-",
                "-",
                "-",
            )
            continue
        va_text = f"{row.prior_val} / {row.prior_poc} / {row.prior_vah}"
        lvn_text = ", ".join(str(p) for p in row.active_lvns) if row.active_lvns else "-"
        table.add_row(
            row.symbol,
            row.name,
            va_text,
            str(row.last_price) if row.last_price is not None else "-",
            row.state,
            lvn_text,
            str(row.cvd),
            row.orderflow_mode.value,
        )
    console.print(table)


@app.command("watch")
def watch(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="TW tickers to stream on Fugle trades channel (max 5 on Free Tier).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip outbound Discord HTTP posts."),
    aggressive_profit_roll: bool = typer.Option(
        False,
        "--aggressive-profit-roll",
        help="Cap post-profit risk using realized intraday profit (worst-case daily PnL >= 0).",
    ),
) -> None:
    """Stream real-time Fugle trades prints (<= 5 symbols) with deterministic risk & alerts."""
    _configure_logging()
    settings = AppSettings()
    try:
        target_symbols = _resolve_symbols(symbols, settings)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not target_symbols:
        typer.echo("Error: At least one Taiwan symbol is required.", err=True)
        raise typer.Exit(code=1)
    if len(target_symbols) > settings.fugle_ws_max_symbols:
        typer.echo(
            f"Error: Fugle Free Tier allows at most {settings.fugle_ws_max_symbols} "
            f"streamed symbols on the trades channel, got {len(target_symbols)}.",
            err=True,
        )
        raise typer.Exit(code=1)
    _require_api_key(settings)

    calendar = TWSessionCalendar()
    today = datetime.now(TAIPEI_TZ).date()
    journal_path = settings.data_dir / "journal.db"
    cache_dir = settings.data_dir / "cache"
    notifier = DiscordNotifier(settings.discord_webhook_url)

    with (
        IntradayJournal(journal_path) as journal,
        FugleRestClient(
            settings.fugle_api_key,
            rpm=settings.fugle_rest_rpm,
            cache_dir=cache_dir,
        ) as rest_client,
    ):
        existing_session = journal.get_daily_session(today)
        risk_engine = IntradayRiskEngine(settings.account_equity, today)
        if existing_session is not None:
            risk_engine.state = existing_session
        else:
            journal.upsert_daily_session(risk_engine.state)

        stream_client = FugleStreamClient(
            settings.fugle_api_key,
            max_symbols=settings.fugle_ws_max_symbols,
        )
        events = asyncio.run(
            run_watch(
                target_symbols,
                settings=settings,
                rest_client=rest_client,
                stream_client=stream_client,
                calendar=calendar,
                risk_engine=risk_engine,
                journal=journal,
                notifier=notifier,
                dry_run=dry_run,
                aggressive_profit_roll=aggressive_profit_roll,
            )
        )

    console.print(f"Watch finished. Signals emitted: {len(events)}")


@app.command("serve")
def serve(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="TW tickers to monitor on trading days (max 5 on Free Tier).",
    ),
    once: bool = typer.Option(
        False,
        "--once",
        help="Run at most today's trading session and exit cleanly on non-trading days or close.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip outbound Discord HTTP posts."),
    aggressive_profit_roll: bool = typer.Option(
        False,
        "--aggressive-profit-roll",
        help="Cap post-profit risk using realized intraday profit (worst-case daily PnL >= 0).",
    ),
) -> None:
    """Auto-start on XTAI trading days, supervise intraday stream, and emit lifecycle alerts."""
    _configure_logging()
    settings = AppSettings()
    try:
        target_symbols = _resolve_symbols(symbols, settings)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if not target_symbols:
        typer.echo("Error: At least one Taiwan symbol is required.", err=True)
        raise typer.Exit(code=1)
    if len(target_symbols) > settings.fugle_ws_max_symbols:
        typer.echo(
            f"Error: Fugle Free Tier allows at most {settings.fugle_ws_max_symbols} "
            f"streamed symbols on the trades channel, got {len(target_symbols)}.",
            err=True,
        )
        raise typer.Exit(code=1)
    _require_api_key(settings)

    if not settings.discord_webhook_url.strip() and not dry_run:
        logging.getLogger(__name__).warning(
            "STOCKPULSE_DISCORD_WEBHOOK_URL is not set; notifications will be skipped."
        )

    calendar = TWSessionCalendar()
    journal_path = settings.data_dir / "journal.db"
    cache_dir = settings.data_dir / "cache"
    notifier = DiscordNotifier(settings.discord_webhook_url)

    async def _run_with_signals() -> list[object]:
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, stop_event.set)
        with (
            IntradayJournal(journal_path) as journal,
            FugleRestClient(
                settings.fugle_api_key,
                rpm=settings.fugle_rest_rpm,
                cache_dir=cache_dir,
            ) as rest_client,
        ):
            stream_client = FugleStreamClient(
                settings.fugle_api_key,
                max_symbols=settings.fugle_ws_max_symbols,
            )
            return list(
                await run_serve(
                    target_symbols,
                    settings=settings,
                    rest_client=rest_client,
                    stream_client=stream_client,
                    calendar=calendar,
                    journal=journal,
                    notifier=notifier,
                    once=once,
                    dry_run=dry_run,
                    aggressive_profit_roll=aggressive_profit_roll,
                    stop_event=stop_event,
                )
            )

    summaries = asyncio.run(_run_with_signals())
    console.print(f"Serve finished. Sessions supervised: {len(summaries)}")


@app.command("backtest")
def backtest(
    symbol: str = typer.Argument(..., help="Taiwan ticker symbol (e.g. 2330)."),
    start: str = typer.Option(..., "--start", help="Start date (YYYY-MM-DD)."),
    end: str = typer.Option(..., "--end", help="End date (YYYY-MM-DD)."),
    record: bool = typer.Option(
        False,
        "--record",
        help="Persist backtest trades and daily risk snapshots to SQLite journal.",
    ),
) -> None:
    """Run a zero-lookahead historical replay using OrderflowMode.BAR_PROXY."""
    _configure_logging()
    settings = AppSettings()
    try:
        norm_symbol = normalize_tw_symbol(symbol)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    start_date = _parse_iso_date("start", start)
    end_date = _parse_iso_date("end", end)
    if start_date > end_date:
        typer.echo(f"Error: start date {start_date} must not follow end date {end_date}.", err=True)
        raise typer.Exit(code=1)
    _require_api_key(settings)

    calendar = TWSessionCalendar()
    journal_path = settings.data_dir / "journal.db"
    cache_dir = settings.data_dir / "cache"

    with (
        IntradayJournal(journal_path) as journal,
        FugleRestClient(
            settings.fugle_api_key,
            rpm=settings.fugle_rest_rpm,
            cache_dir=cache_dir,
        ) as rest_client,
    ):
        runner = BacktestRunner(rest_client, calendar, settings, journal=journal)
        report = runner.run(norm_symbol, start_date, end_date, record_to_journal=record)

    table = Table(
        title=f"Backtest Report: {report.symbol} ({report.start_date} ~ {report.end_date})"
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Orderflow Mode", report.orderflow_mode.value)
    table.add_row("Trading Days Evaluated", str(report.trading_days_evaluated))
    table.add_row("Starting Equity", f"{report.starting_equity} TWD")
    table.add_row("Ending Equity", f"{report.ending_equity} TWD")
    table.add_row("Total Trades", str(report.summary.total_trades))
    table.add_row("Win / Loss", f"{report.summary.winning_trades} / {report.summary.losing_trades}")
    win_pct = (report.summary.win_rate * Decimal("100")).quantize(Decimal("0.01"))
    table.add_row("Win Rate", f"{win_pct}%")
    table.add_row("Gross PnL", f"{report.summary.gross_pnl} TWD")
    table.add_row("Fees & Tax", f"{report.summary.total_fees_and_tax} TWD")
    table.add_row("Net PnL", f"{report.summary.net_pnl} TWD")
    pf = (
        f"{report.summary.profit_factor.quantize(Decimal('0.01'))}"
        if report.summary.profit_factor is not None
        else "N/A"
    )
    table.add_row("Profit Factor", pf)
    table.add_row("Expectancy", f"{report.summary.expectancy.quantize(Decimal('0.01'))} TWD")
    table.add_row("Max Drawdown", f"{report.summary.max_drawdown} TWD")
    table.add_row("Daily Halts", str(report.daily_halts))
    console.print(table)


@app.command("journal")
def journal_cmd(
    days: int | None = typer.Option(
        None,
        "--days",
        min=1,
        help="Optional rolling day lookback window.",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Filter trades by mode: LIVE or BACKTEST.",
    ),
) -> None:
    """Display SQLite intraday journal summary and recent trade records."""
    settings = AppSettings()
    norm_mode: str | None = None
    if mode is not None:
        norm_mode = mode.strip().upper()
        if norm_mode not in {"LIVE", "BACKTEST"}:
            typer.echo(f"Error: Invalid --mode {mode!r}. Expected LIVE or BACKTEST.", err=True)
            raise typer.Exit(code=1)

    journal_path = settings.data_dir / "journal.db"
    with IntradayJournal(journal_path) as journal:
        summary = journal.summarize(days=days, mode=norm_mode)
        trades = journal.list_trades(days=days, mode=norm_mode)

    summary_table = Table(title=f"Intraday Journal Summary ({norm_mode or 'ALL'})")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", justify="right", style="bold")
    summary_table.add_row("Total Trades", str(summary.total_trades))
    summary_table.add_row("Win / Loss", f"{summary.winning_trades} / {summary.losing_trades}")
    win_pct = (summary.win_rate * Decimal("100")).quantize(Decimal("0.01"))
    summary_table.add_row("Win Rate", f"{win_pct}%")
    summary_table.add_row("Gross PnL", f"{summary.gross_pnl} TWD")
    summary_table.add_row("Fees & Tax", f"{summary.total_fees_and_tax} TWD")
    summary_table.add_row("Net PnL", f"{summary.net_pnl} TWD")
    summary_table.add_row("Max Drawdown", f"{summary.max_drawdown} TWD")
    pf = (
        f"{summary.profit_factor.quantize(Decimal('0.01'))}"
        if summary.profit_factor is not None
        else "N/A"
    )
    summary_table.add_row("Profit Factor", pf)
    console.print(summary_table)

    trades_table = Table(title=f"Recent Trades ({min(len(trades), 20)} / {len(trades)})")
    trades_table.add_column("Date")
    trades_table.add_column("Symbol", style="cyan")
    trades_table.add_column("Side")
    trades_table.add_column("Mode")
    trades_table.add_column("Entry", justify="right")
    trades_table.add_column("Exit", justify="right")
    trades_table.add_column("Shares", justify="right")
    trades_table.add_column("Net PnL", justify="right")
    trades_table.add_column("Reason")
    for trade in trades[-20:]:
        trades_table.add_row(
            trade.trade_date.isoformat(),
            trade.symbol,
            trade.side.value,
            trade.mode,
            str(trade.entry_price),
            str(trade.exit_price),
            str(trade.shares),
            str(trade.net_pnl),
            trade.exit_reason,
        )
    console.print(trades_table)

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

import typer
from rich.console import Console
from rich.table import Table

from stockpulse.backtest import BacktestRunner
from stockpulse.config import AppSettings, StrategyMode, dedupe_tw_symbols, normalize_tw_symbol
from stockpulse.journal import IntradayJournal, JournalTradeRecord
from stockpulse.market.calendar import TAIPEI_TZ, TWSessionCalendar
from stockpulse.market.fugle import FugleRestClient, FugleStreamClient
from stockpulse.market.models import TradeSide
from stockpulse.market.ticks import is_valid_tick
from stockpulse.notify import DiscordNotifier
from stockpulse.risk.engine import (
    BOARD_LOT_SHARES,
    IntradayRiskEngine,
    calculate_leg_commission,
    calculate_trade_pnl,
    compute_cost_adjusted_be,
)
from stockpulse.risk.swing import OpenSwingPosition, SwingRiskEngine
from stockpulse.runner import load_swing_risk_engine, run_scan, run_watch
from stockpulse.scheduler import run_serve
from stockpulse.screener import select_daily_symbols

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
position_app = typer.Typer(
    name="position",
    help="Manage cross-day Cash Swing open positions and swing risk state.",
    no_args_is_help=True,
)
app.add_typer(position_app, name="position")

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


def _parse_price(label: str, raw: str) -> Decimal:
    """Parse a CLI price string into a finite, strictly positive ``Decimal``."""
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        typer.echo(f"Error: Invalid {label} price {raw!r}. Expected a decimal number.", err=True)
        raise typer.Exit(code=1) from exc
    if not value.is_finite() or value <= Decimal("0"):
        typer.echo(
            f"Error: {label} price {raw!r} must be a finite strictly positive decimal.",
            err=True,
        )
        raise typer.Exit(code=1)
    if not is_valid_tick(value):
        typer.echo(
            f"Error: {label} price {value} is not aligned to a TWSE/TPEx tick size.",
            err=True,
        )
        raise typer.Exit(code=1)
    return value


def _resolve_strategy_mode(raw_mode: str | None, settings: AppSettings) -> AppSettings:
    """Return ``settings`` with an optional CLI ``--mode`` override applied."""
    if raw_mode is None:
        return settings
    try:
        resolved = StrategyMode(raw_mode.strip().lower())
    except ValueError as exc:
        typer.echo(
            f"Error: Invalid --mode {raw_mode!r}. Expected swing or intraday.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    updates: dict[str, object] = {"strategy_mode": resolved}
    if resolved is StrategyMode.SWING and "allow_odd_lot" not in settings.model_fields_set:
        updates["allow_odd_lot"] = True
    return settings.model_copy(update=updates)


def _resolve_auto_select(
    auto_select: bool | None,
    symbols: list[str] | None,
    settings: AppSettings,
) -> bool:
    """Resolve intraday-only dynamic watchlist selection for ``watch`` and ``serve``."""
    if auto_select is True and settings.strategy_mode != StrategyMode.INTRADAY:
        typer.echo(
            "Error: --auto-select is supported in intraday mode only.",
            err=True,
        )
        raise typer.Exit(code=1)
    if settings.strategy_mode != StrategyMode.INTRADAY:
        return False
    if auto_select is not None:
        return auto_select
    return settings.auto_select_symbols and not symbols


def _load_swing_engine(
    journal: IntradayJournal, settings: AppSettings
) -> SwingRiskEngine:
    """Rebuild a ``SwingRiskEngine`` from persisted state, or initialize from settings."""
    return load_swing_risk_engine(journal, settings)


@position_app.command("list")
def position_list() -> None:
    """Show open Cash Swing positions and the swing risk summary."""
    settings = AppSettings()
    with IntradayJournal(settings.data_dir / "journal.db") as journal:
        engine = _load_swing_engine(journal, settings)

    positions = sorted(
        engine.state.open_positions.values(), key=lambda p: (p.entry_date, p.symbol)
    )
    table = Table(title="Open Cash Swing Positions")
    table.add_column("Symbol", style="cyan")
    table.add_column("Shares", justify="right")
    table.add_column("Entry", justify="right")
    table.add_column("Stop", justify="right")
    table.add_column("Entry Date")
    table.add_column("Cost Basis", justify="right")
    table.add_column("BE", justify="right")
    table.add_column("Target", justify="right")
    for pos in positions:
        try:
            be = compute_cost_adjusted_be(
                TradeSide.LONG,
                pos.entry_price,
                pos.shares,
                settings.broker_fee_discount,
                day_trade=False,
                symbol=pos.symbol,
                board_lot=BOARD_LOT_SHARES,
                odd_lot_min_commission=settings.odd_lot_min_commission,
            )
            be_text = str(be)
        except ValueError:
            be_text = "-"
        table.add_row(
            pos.symbol,
            str(pos.shares),
            str(pos.entry_price),
            str(pos.stop_price),
            pos.entry_date.isoformat(),
            str(pos.cost_basis),
            be_text,
            str(pos.target_price) if pos.target_price is not None else "-",
        )
    if not positions:
        typer.echo("No open swing positions.")
    console.print(table)

    state = engine.state
    drawdown_pct = (
        Decimal("0")
        if state.equity >= state.high_water_mark
        else (state.high_water_mark - state.equity) / state.high_water_mark * Decimal("100")
    )
    summary = Table(title="Swing Risk Summary")
    summary.add_column("Field", style="cyan")
    summary.add_column("Value", justify="right", style="bold")
    summary.add_row("Equity", f"{state.equity} TWD")
    summary.add_row("Available Cash", f"{state.equity - engine.open_cost_basis} TWD")
    summary.add_row("Realized PnL", f"{state.realized_pnl} TWD")
    summary.add_row("High-Water Mark", f"{state.high_water_mark} TWD")
    summary.add_row("Drawdown", f"{drawdown_pct.quantize(Decimal('0.01'))}%")
    summary.add_row("Trades Closed", str(state.trades_closed))
    summary.add_row("Halt", state.halt_reason if state.halted else "NONE")
    console.print(summary)


@position_app.command("open")
def position_open(
    symbol: str = typer.Argument(..., help="Taiwan ticker symbol (e.g. 2330)."),
    shares: int = typer.Option(..., "--shares", min=1, help="Share quantity (odd lots allowed)."),
    entry: str = typer.Option(..., "--entry", help="Entry price (valid TW tick decimal)."),
    stop: str = typer.Option(..., "--stop", help="Protective stop price (must be < entry)."),
    entry_date: str | None = typer.Option(
        None, "--entry-date", help="Entry date YYYY-MM-DD (defaults to today, Taipei)."
    ),
    target: str | None = typer.Option(
        None, "--target", help="Optional take-profit target price."
    ),
    trend_extension: bool = typer.Option(
        False, "--trend-extension", help="Tag the position as a trend-extension entry."
    ),
) -> None:
    """Open a Cash Swing position with exact Decimal risk checks, persisting to SQLite."""
    settings = AppSettings()
    try:
        norm_symbol = normalize_tw_symbol(symbol)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    entry_price = _parse_price("entry", entry)
    stop_price = _parse_price("stop", stop)
    target_price: Decimal | None = None
    if target is not None:
        target_price = _parse_price("target", target)
    if stop_price >= entry_price:
        typer.echo(
            f"Error: stop price {stop_price} must be strictly below entry {entry_price} "
            "for a LONG swing position.",
            err=True,
        )
        raise typer.Exit(code=1)

    parsed_entry_date = (
        _parse_iso_date("entry-date", entry_date)
        if entry_date is not None
        else datetime.now(TAIPEI_TZ).date()
    )

    buy_commission = calculate_leg_commission(
        entry_price * Decimal(shares),
        settings.broker_fee_discount,
        is_odd_lot=shares < BOARD_LOT_SHARES,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )
    cost_basis = entry_price * Decimal(shares) + buy_commission
    risk_amount = -calculate_trade_pnl(
        TradeSide.LONG,
        entry_price,
        stop_price,
        shares,
        settings.broker_fee_discount,
        day_trade=False,
        symbol=norm_symbol,
        board_lot=BOARD_LOT_SHARES,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )[2]
    cost_adjusted_be = compute_cost_adjusted_be(
        TradeSide.LONG,
        entry_price,
        shares,
        settings.broker_fee_discount,
        day_trade=False,
        symbol=norm_symbol,
        board_lot=BOARD_LOT_SHARES,
        odd_lot_min_commission=settings.odd_lot_min_commission,
    )

    position = OpenSwingPosition(
        symbol=norm_symbol,
        entry_date=parsed_entry_date,
        entry_price=entry_price,
        stop_price=stop_price,
        shares=shares,
        cost_basis=cost_basis,
        risk_amount=risk_amount,
        target_price=target_price,
    )

    with IntradayJournal(settings.data_dir / "journal.db") as journal:
        engine = _load_swing_engine(journal, settings)
        try:
            engine.register_open_position(position)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        source = "TREND_EXTENSION" if trend_extension else "MANUAL"
        with journal.transaction():
            journal.upsert_open_position(position, source=source)
            journal.upsert_portfolio_state(engine.state, mode="swing")

    typer.echo(
        f"Opened {norm_symbol}: {shares} @ {entry_price}, stop {stop_price}, "
        f"cost basis {cost_basis} TWD (buy commission {buy_commission}), "
        f"BE {cost_adjusted_be}, risk {risk_amount} TWD."
    )


@position_app.command("close")
def position_close(
    symbol: str = typer.Argument(..., help="Taiwan ticker symbol of the open position."),
    exit_price: str = typer.Option(..., "--exit", help="Exit price (valid TW tick decimal)."),
    exit_date: str | None = typer.Option(
        None, "--exit-date", help="Exit date YYYY-MM-DD (defaults to today, Taipei)."
    ),
    reason: str = typer.Option("MANUAL_CLOSE", "--reason", help="Journal exit reason tag."),
) -> None:
    """Close an open Cash Swing position with statutory swing tax and T+1 enforcement."""
    settings = AppSettings()
    try:
        norm_symbol = normalize_tw_symbol(symbol)
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    parsed_exit_price = _parse_price("exit", exit_price)
    parsed_exit_date = (
        _parse_iso_date("exit-date", exit_date)
        if exit_date is not None
        else datetime.now(TAIPEI_TZ).date()
    )

    with IntradayJournal(settings.data_dir / "journal.db") as journal:
        engine = _load_swing_engine(journal, settings)
        position = engine.state.open_positions.get(norm_symbol)
        if position is None:
            typer.echo(f"Error: no open swing position for {norm_symbol}.", err=True)
            raise typer.Exit(code=1)

        gross_pnl, fees_and_tax, net_pnl = calculate_trade_pnl(
            TradeSide.LONG,
            position.entry_price,
            parsed_exit_price,
            position.shares,
            settings.broker_fee_discount,
            day_trade=False,
            symbol=norm_symbol,
            board_lot=BOARD_LOT_SHARES,
            odd_lot_min_commission=settings.odd_lot_min_commission,
        )

        try:
            engine.record_closed_trade(norm_symbol, parsed_exit_date, net_pnl)
        except ValueError as exc:
            # T0_SELL_FORBIDDEN and friends: refuse before mutating SQLite.
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

        with journal.transaction():
            journal.record_trade(
                JournalTradeRecord(
                    trade_date=parsed_exit_date,
                    symbol=norm_symbol,
                    side=TradeSide.LONG,
                    mode="SWING_LIVE",
                    entry_time=datetime.combine(
                        position.entry_date, datetime.min.time(), tzinfo=TAIPEI_TZ
                    ),
                    exit_time=datetime.combine(
                        parsed_exit_date, datetime.min.time(), tzinfo=TAIPEI_TZ
                    ),
                    entry_price=position.entry_price,
                    exit_price=parsed_exit_price,
                    stop_price=position.stop_price,
                    shares=position.shares,
                    gross_pnl=gross_pnl,
                    fees_and_tax=fees_and_tax,
                    net_pnl=net_pnl,
                    exit_reason=reason,
                    notes="Cash Swing cross-day close",
                )
            )
            journal.delete_open_position(norm_symbol)
            journal.upsert_portfolio_state(engine.state, mode="swing")
        state = engine.state

    typer.echo(
        f"Closed {norm_symbol}: gross {gross_pnl} TWD, fees & tax {fees_and_tax} TWD, "
        f"net {net_pnl} TWD. Equity {state.equity} TWD, HWM {state.high_water_mark} TWD."
    )
    if state.halted:
        typer.echo(f"WARNING: {state.halt_reason} triggered - new entries are blocked.")


@position_app.command("reset-halt")
def position_reset_halt() -> None:
    """Clear a triggered PORTFOLIO_DRAWDOWN_HALT and rebase the High-Water Mark."""
    settings = AppSettings()
    with IntradayJournal(settings.data_dir / "journal.db") as journal:
        engine = _load_swing_engine(journal, settings)
        try:
            engine.reset_drawdown_halt()
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        journal.upsert_portfolio_state(engine.state, mode="swing")
    typer.echo(
        "Drawdown halt reset. High-Water Mark rebased to "
        f"{engine.state.high_water_mark} TWD."
    )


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


@app.command("select")
def select(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="Optional candidate TW tickers (defaults to STOCKPULSE_CANDIDATE_SYMBOLS).",
    ),
    trade_date_str: str | None = typer.Option(
        None,
        "--date",
        help="Target trading date YYYY-MM-DD (defaults to today, Taipei).",
    ),
    equity: str | None = typer.Option(
        None,
        "--equity",
        help="Optional TWD equity override for board-lot affordability check.",
    ),
    max_symbols: int | None = typer.Option(
        None,
        "--max-symbols",
        min=1,
        max=5,
        help="Maximum symbols to select (defaults to STOCKPULSE_FUGLE_WS_MAX_SYMBOLS).",
    ),
) -> None:
    """Screen candidate stocks for today's board-lot affordable, day-trade-eligible top 5."""
    _configure_logging()
    settings = AppSettings()
    try:
        candidates = (
            dedupe_tw_symbols(symbols) if symbols else settings.candidate_symbol_list
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if not candidates:
        typer.echo("Error: At least one candidate Taiwan symbol is required.", err=True)
        raise typer.Exit(code=1)

    target_date = (
        _parse_iso_date("date", trade_date_str)
        if trade_date_str is not None
        else datetime.now(TAIPEI_TZ).date()
    )
    equity_override: Decimal | None = None
    if equity is not None:
        try:
            equity_override = Decimal(equity)
        except InvalidOperation as exc:
            typer.echo(f"Error: Invalid equity {equity!r}.", err=True)
            raise typer.Exit(code=1) from exc
        if not equity_override.is_finite() or equity_override <= Decimal("0"):
            typer.echo("Error: equity must be a finite positive decimal.", err=True)
            raise typer.Exit(code=1)

    _require_api_key(settings)
    calendar = TWSessionCalendar()
    cache_dir = settings.data_dir / "cache"
    with FugleRestClient(
        settings.fugle_api_key,
        rpm=settings.fugle_rest_rpm,
        cache_dir=cache_dir,
    ) as rest_client:
        result = select_daily_symbols(
            candidates,
            trade_date=target_date,
            settings=settings,
            rest_client=rest_client,
            calendar=calendar,
            equity_override=equity_override,
            max_symbols=max_symbols,
        )

    table = Table(
        title=(
            f"Daily Watchlist Selection ({result.trade_date}, "
            f"Prior {result.prior_trade_date}, Equity {result.equity_budget} TWD)"
        )
    )
    table.add_column("Selected")
    table.add_column("Symbol", style="cyan")
    table.add_column("Name")
    table.add_column("Ref Price", justify="right")
    table.add_column("1-Lot Cost", justify="right")
    table.add_column("DT")
    table.add_column("Prior Turnover", justify="right")
    table.add_column("Status")
    for ev in result.evaluations:
        status = "SELECTED" if ev.selected else (ev.reject_reason or "RANKED_OUT")
        table.add_row(
            "YES" if ev.selected else "-",
            ev.symbol,
            ev.name,
            str(ev.reference_price) if ev.reference_price is not None else "-",
            str(ev.board_lot_cost) if ev.board_lot_cost is not None else "-",
            "YES" if ev.can_day_trade else ("BUY" if ev.can_buy_day_trade else "NO"),
            f"{ev.prior_turnover:,.0f}" if ev.prior_turnover > Decimal("0") else "-",
            status,
        )
    console.print(table)
    typer.echo(f"Selected ({len(result.selected_symbols)}): {','.join(result.selected_symbols)}")


@app.command("scan")
def scan(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="Optional TW tickers to scan (defaults to STOCKPULSE_SYMBOLS).",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Strategy mode: swing or intraday (defaults to STOCKPULSE_STRATEGY_MODE).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip outbound Discord HTTP posts."),
    notify: bool = typer.Option(False, "--notify", help="Send summary embed to Discord."),
) -> None:
    """Run a throttled REST Auction Market snapshot scan across Taiwan symbols."""
    _configure_logging()
    settings = _resolve_strategy_mode(mode, AppSettings())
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

    va_col = "Prior Weekly VAL/POC/VAH" if settings.strategy_mode == StrategyMode.SWING else (
        "Prior VAL/POC/VAH"
    )
    table = Table(
        title=f"StockPulse Scan [{settings.strategy_mode.value}] ({len(rows)} symbols)"
    )
    table.add_column("Symbol", style="cyan")
    table.add_column("Name")
    table.add_column(va_col)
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
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Strategy mode: swing or intraday (defaults to STOCKPULSE_STRATEGY_MODE).",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Skip outbound Discord HTTP posts."),
    aggressive_profit_roll: bool = typer.Option(
        False,
        "--aggressive-profit-roll",
        help="Cap post-profit risk using realized intraday profit (worst-case daily PnL >= 0).",
    ),
    auto_select: bool | None = typer.Option(
        None,
        "--auto-select/--no-auto-select",
        help="Dynamically pick today's affordable day-trade top symbols from candidate pool.",
    ),
) -> None:
    """Stream real-time Fugle trades prints (<= 5 symbols) with deterministic risk & alerts."""
    _configure_logging()
    settings = _resolve_strategy_mode(mode, AppSettings())
    use_auto_select = _resolve_auto_select(auto_select, symbols, settings)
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
        risk_engine: IntradayRiskEngine | SwingRiskEngine
        if settings.strategy_mode == StrategyMode.SWING:
            risk_engine = load_swing_risk_engine(journal, settings)
            journal.upsert_portfolio_state(risk_engine.state, mode="swing")
        else:
            existing_session = journal.get_daily_session(today)
            risk_engine = IntradayRiskEngine(
                settings.account_equity,
                today,
                base_risk_pct=settings.intraday_risk_pct,
                daily_max_loss_pct=settings.intraday_daily_max_loss_pct,
                enforce_cash_cap=settings.enforce_cash_cap,
            )
            if existing_session is not None:
                risk_engine.state = existing_session
            else:
                journal.upsert_daily_session(risk_engine.state)

        stream_symbols = target_symbols
        if (
            use_auto_select
            and settings.strategy_mode == StrategyMode.INTRADAY
            and settings.candidate_symbol_list
        ):
            equity_for_screen = settings.account_equity
            if isinstance(risk_engine, IntradayRiskEngine):
                session_equity = (
                    risk_engine.state.starting_equity + risk_engine.state.realized_pnl
                )
                if session_equity > Decimal("0"):
                    equity_for_screen = session_equity
            selection = select_daily_symbols(
                settings.candidate_symbol_list,
                trade_date=today,
                settings=settings,
                rest_client=rest_client,
                calendar=calendar,
                equity_override=equity_for_screen,
            )
            if selection.selected_symbols:
                stream_symbols = selection.selected_symbols

        stream_client = FugleStreamClient(
            settings.fugle_api_key,
            max_symbols=settings.fugle_ws_max_symbols,
        )
        events = asyncio.run(
            run_watch(
                stream_symbols,
                settings=settings,
                rest_client=rest_client,
                stream_client=stream_client,
                calendar=calendar,
                risk_engine=risk_engine,
                journal=journal,
                notifier=notifier,
                dry_run=dry_run,
                aggressive_profit_roll=aggressive_profit_roll,
                session_date=today,
            )
        )

    console.print(f"Watch finished. Signals emitted: {len(events)}")


@app.command("serve")
def serve(
    symbols: list[str] | None = typer.Argument(
        default=None,
        help="TW tickers to monitor on trading days (max 5 on Free Tier).",
    ),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Strategy mode: swing or intraday (defaults to STOCKPULSE_STRATEGY_MODE).",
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
    auto_select: bool | None = typer.Option(
        None,
        "--auto-select/--no-auto-select",
        help="Dynamically re-select affordable day-trade top symbols before each session.",
    ),
) -> None:
    """Auto-start on XTAI trading days, supervise live stream, and emit lifecycle alerts."""
    _configure_logging()
    settings = _resolve_strategy_mode(mode, AppSettings())
    use_auto_select = _resolve_auto_select(auto_select, symbols, settings)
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
                    auto_select_symbols=use_auto_select,
                    candidate_symbols=settings.candidate_symbol_list,
                    stop_event=stop_event,
                )
            )

    summaries = asyncio.run(_run_with_signals())
    console.print(f"Serve finished. Sessions supervised: {len(summaries)}")


@app.command("backtest")
def backtest(
    symbol: str | None = typer.Argument(
        default=None,
        help="Taiwan ticker symbol (e.g. 2303). Omit or pass --dynamic for daily pool replay.",
    ),
    start: str = typer.Option(..., "--start", help="Start date (YYYY-MM-DD)."),
    end: str = typer.Option(..., "--end", help="End date (YYYY-MM-DD)."),
    mode: str | None = typer.Option(
        None,
        "--mode",
        help="Strategy mode: swing or intraday (defaults to STOCKPULSE_STRATEGY_MODE).",
    ),
    dynamic: bool = typer.Option(
        False,
        "--dynamic",
        help="Replay intraday pool with daily zero-lookahead symbol selection.",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Persist backtest trades and daily risk snapshots to SQLite journal.",
    ),
) -> None:
    """Run a zero-lookahead historical replay using OrderflowMode.BAR_PROXY."""
    _configure_logging()
    settings = _resolve_strategy_mode(mode, AppSettings())

    start_date = _parse_iso_date("start", start)
    end_date = _parse_iso_date("end", end)
    if start_date > end_date:
        typer.echo(f"Error: start date {start_date} must not follow end date {end_date}.", err=True)
        raise typer.Exit(code=1)

    run_dynamic_mode = dynamic or symbol is None
    if run_dynamic_mode and settings.strategy_mode != StrategyMode.INTRADAY:
        typer.echo("Error: --dynamic backtest is supported in intraday mode only.", err=True)
        raise typer.Exit(code=1)

    norm_symbol: str | None = None
    if not run_dynamic_mode:
        assert symbol is not None
        try:
            norm_symbol = normalize_tw_symbol(symbol)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc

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
        if run_dynamic_mode:
            dyn_report = runner.run_dynamic(
                settings.candidate_symbol_list,
                start_date,
                end_date,
                record_to_journal=record,
            )
            table = Table(
                title=(
                    f"Dynamic Intraday Backtest ({dyn_report.start_date} ~ "
                    f"{dyn_report.end_date}, {len(dyn_report.candidate_symbols)} candidates)"
                )
            )
            table.add_column("Metric", style="cyan")
            table.add_column("Value", justify="right", style="bold")
            table.add_row("Orderflow Mode", dyn_report.orderflow_mode.value)
            table.add_row("Trading Days Evaluated", str(dyn_report.trading_days_evaluated))
            table.add_row("Starting Equity", f"{dyn_report.starting_equity} TWD")
            table.add_row("Ending Equity", f"{dyn_report.ending_equity} TWD")
            table.add_row("Total Trades", str(dyn_report.summary.total_trades))
            table.add_row(
                "Win / Loss",
                f"{dyn_report.summary.winning_trades} / {dyn_report.summary.losing_trades}",
            )
            win_pct = (dyn_report.summary.win_rate * Decimal("100")).quantize(Decimal("0.01"))
            table.add_row("Win Rate", f"{win_pct}%")
            table.add_row("Gross PnL", f"{dyn_report.summary.gross_pnl} TWD")
            table.add_row("Fees & Tax", f"{dyn_report.summary.total_fees_and_tax} TWD")
            table.add_row("Net PnL", f"{dyn_report.summary.net_pnl} TWD")
            table.add_row("Max Drawdown", f"{dyn_report.summary.max_drawdown} TWD")
            table.add_row("Daily Halts", str(dyn_report.daily_halts))
            console.print(table)
            return

        assert norm_symbol is not None
        report = runner.run(norm_symbol, start_date, end_date, record_to_journal=record)

    table = Table(
        title=f"Backtest Report: {report.symbol} ({report.start_date} ~ {report.end_date})"
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Strategy Mode", report.strategy_mode.value)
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
    halts_label = (
        "Drawdown Halts" if report.strategy_mode == StrategyMode.SWING else "Daily Halts"
    )
    table.add_row(halts_label, str(report.daily_halts))
    if report.strategy_mode == StrategyMode.SWING or report.open_positions_at_end > 0:
        table.add_row("Open Positions", str(report.open_positions_at_end))
        table.add_row("Ending Unrealized PnL", f"{report.ending_unrealized_pnl} TWD")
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
        help="Filter trades by mode: LIVE, BACKTEST, SWING_LIVE, SWING_BACKTEST, or ALL.",
    ),
) -> None:
    """Display SQLite journal summary and recent trade records."""
    settings = AppSettings()
    valid_modes = {"LIVE", "BACKTEST", "SWING_LIVE", "SWING_BACKTEST", "ALL"}
    norm_mode: str | None = None
    if mode is not None:
        raw = mode.strip().upper()
        if raw not in valid_modes:
            typer.echo(
                f"Error: Invalid --mode {mode!r}. "
                "Expected LIVE, BACKTEST, SWING_LIVE, SWING_BACKTEST, or ALL.",
                err=True,
            )
            raise typer.Exit(code=1)
        norm_mode = None if raw == "ALL" else raw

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

from __future__ import annotations

import logging
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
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
from stockpulse.features import resolve_us_sector_etf
from stockpulse.journal import JOURNAL_STORAGE_KEY, PredictionJournal
from stockpulse.market import TradingCalendar
from stockpulse.notify import format_dry_run_summary
from stockpulse.pipeline import build_market_provider, run_daily_advisory
from stockpulse.risk import apply_buy, apply_sell
from stockpulse.storage import GcsStorage, LocalStorage, StorageBackend, sync_storage
from stockpulse.training import (
    REQUIRED_ARTIFACT_FILES,
    ArtifactStore,
    ColabTrainingRunner,
    EnsembleTrainer,
    TrainingConfig,
    WalkForwardReport,
    build_training_universe,
)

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
logger = logging.getLogger(__name__)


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


def _sync_backends(
    direction: Literal["push", "pull"],
    *,
    include_journal: bool = False,
    include_artifacts: bool = False,
) -> None:
    cfg = _settings()
    if not cfg.gcs_bucket:
        console.print("[red]Error:[/red] STOCKPULSE_GCS_BUCKET is not configured.")
        raise typer.Exit(code=1)
    local = LocalStorage(cfg.workspace_root)
    remote = GcsStorage(bucket_name=cfg.gcs_bucket, prefix=cfg.gcs_prefix)
    source = local if direction == "push" else remote
    dest = remote if direction == "push" else local

    keys = [WATCHLIST_KEY, PORTFOLIO_KEY, RISK_KEY]
    if include_journal:
        keys.append(JOURNAL_STORAGE_KEY)
    if include_artifacts:
        store = ArtifactStore(source)
        for mkt in (Market.TW, Market.US):
            pointer = store.read_active_version(mkt)
            if pointer is not None:
                keys.append(store.active_version_key(mkt))
                prefix = store.artifact_prefix(mkt, pointer.version)
                keys.extend(f"{prefix}/{fname}" for fname in REQUIRED_ARTIFACT_FILES)

    synced = sync_storage(source, dest, keys)
    if direction == "push":
        console.print(f"[green]Pushed to GCS:[/green] {synced}")
    else:
        console.print(f"[green]Pulled from GCS:[/green] {synced}")


@sync_app.command("push")
def sync_push(
    include_journal: bool = typer.Option(
        False, "--include-journal", help="Also push SQLite prediction journal."
    ),
    include_artifacts: bool = typer.Option(
        False, "--include-artifacts", help="Also push active model artifacts."
    ),
) -> None:
    """Push local config YAML files (and optional journal/artifacts) to GCS."""
    _sync_backends(
        "push",
        include_journal=include_journal,
        include_artifacts=include_artifacts,
    )


@sync_app.command("pull")
def sync_pull(
    include_journal: bool = typer.Option(
        False, "--include-journal", help="Also pull SQLite prediction journal."
    ),
    include_artifacts: bool = typer.Option(
        False, "--include-artifacts", help="Also pull active model artifacts."
    ),
) -> None:
    """Pull config YAML files (and optional journal/artifacts) from GCS."""
    _sync_backends(
        "pull",
        include_journal=include_journal,
        include_artifacts=include_artifacts,
    )


@app.command("run")
def run_advisory(
    market: str = typer.Option(..., "--market", "-m", help="Target market: tw or us."),
    on_date: str | None = typer.Option(
        None, "--date", help="Override trade date (YYYY-MM-DD)."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview recommendations without writing state or posting Discord."
    ),
    force: bool = typer.Option(
        False, "--force", help="Run even if the date is marked closed on the exchange calendar."
    ),
    no_llm: bool = typer.Option(
        False, "--no-llm", help="Skip Gemini API calls and generate deterministic summary."
    ),
) -> None:
    """Run the post-open (+1h) prediction, risk, Gemini advisory, and Discord pipeline."""
    mkt = _parse_market(market)
    target_date = date.fromisoformat(on_date) if on_date else None
    cfg = _settings()
    try:
        result = run_daily_advisory(
            market=mkt,
            settings=cfg,
            trade_date=target_date,
            dry_run=dry_run,
            force=force,
            use_llm=not no_llm,
        )
    except Exception as exc:
        console.print(f"[red]Run failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if result.skipped:
        console.print(f"[yellow]Skipped:[/yellow] {result.skip_reason}")
        return

    assert result.report is not None
    if dry_run:
        console.print(format_dry_run_summary(result.report, drift_report=result.drift_report))
    else:
        console.print(
            f"[green]Completed {mkt.value} run[/green] ({result.trade_date.isoformat()}) | "
            f"model={result.model_version} | records={result.journal_records_written} | "
            f"discord_messages={len(result.discord_payloads)}"
        )


@app.command("train")
def train_models(
    market: str = typer.Option(
        "all", "--market", "-m", help="Market to train: tw, us, or all."
    ),
    gpu: str = typer.Option(
        "L4", "--gpu", help="Colab GPU accelerator: T4, L4, G4, A100, or H100."
    ),
    local: bool = typer.Option(
        False, "--local", help="Run CPU training locally instead of google-colab-cli."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Print planned Colab commands without executing."
    ),
    version: str | None = typer.Option(
        None, "--version", help="Optional explicit model version tag."
    ),
    lookback_days: int = typer.Option(
        730, "--lookback-days", help="Historical daily lookback window in calendar days."
    ),
    timeout_seconds: int = typer.Option(
        1800, "--timeout", help="Colab execution timeout in seconds."
    ),
    target_mode: str = typer.Option(
        "alpha",
        "--target-mode",
        help="Training target mode: 'alpha' (benchmark-relative) or 'absolute' (up-move).",
    ),
    val_dates: int = typer.Option(
        20,
        "--val-dates",
        min=5,
        help="Trading dates per walk-forward validation fold (>= 5).",
    ),
    colab_auth: str | None = typer.Option(
        None,
        "--colab-auth",
        help=(
            "Colab auth strategy: 'oauth2' (OS keyring) or 'adc' (headless ADC). "
            "Defaults to STOCKPULSE_COLAB_AUTH."
        ),
    ),
) -> None:
    """Train versioned TW/US ensemble models via google-colab-cli GPU or local CPU."""
    if target_mode not in ("alpha", "absolute"):
        raise typer.BadParameter("--target-mode must be 'alpha' or 'absolute'")
    cleaned = market.strip().upper()
    markets = [Market.TW, Market.US] if cleaned == "ALL" else [_parse_market(cleaned)]

    cfg = _settings()
    resolved_colab_auth = (colab_auth or cfg.colab_auth).strip().lower()
    if resolved_colab_auth not in ("oauth2", "adc"):
        raise typer.BadParameter("--colab-auth must be 'oauth2' or 'adc'")
    storage = cfg.build_storage()
    watchlist = load_watchlist(storage)

    for mkt in markets:
        symbols = build_training_universe(mkt, watchlist=watchlist)
        if local:
            provider = build_market_provider(mkt, cfg, storage)
            end_d = date.today()
            start_d = end_d - timedelta(days=lookback_days)
            benchmark = watchlist.for_market(mkt).benchmark
            benchmark_bars = provider.fetch_daily_history(benchmark, start_d, end_d)
            # US macro regime (^VIX / ^TNX) & sector ETF bars; fall back gracefully when unavailable
            vix_bars: object = None
            tnx_bars: object = None
            sector_bars_by_etf: dict[str, object] = {}
            if mkt is Market.US:
                try:
                    vix_bars = provider.fetch_daily_history("^VIX", start_d, end_d)
                except Exception as exc:
                    logger.warning("Failed to fetch ^VIX daily history: %s", exc)
                try:
                    tnx_bars = provider.fetch_daily_history("^TNX", start_d, end_d)
                except Exception as exc:
                    logger.warning("Failed to fetch ^TNX daily history: %s", exc)
                required_etfs = sorted(
                    {etf for sym in symbols if (etf := resolve_us_sector_etf(sym)) is not None}
                )
                for etf in required_etfs:
                    try:
                        etf_df = provider.fetch_daily_history(etf, start_d, end_d)
                        if not etf_df.empty:
                            sector_bars_by_etf[etf] = etf_df
                    except Exception as exc:
                        logger.warning(
                            "Failed to fetch US sector ETF %s daily history: %s", etf, exc
                        )
            panel: dict[str, object] = {}
            chips_by_symbol: dict[str, object] = {}
            margin_by_symbol: dict[str, object] = {}
            for sym in symbols:
                bars = provider.fetch_daily_history(sym, start_d, end_d)
                if not bars.empty:
                    panel[sym] = bars
                    if mkt is Market.TW and hasattr(provider, "fetch_institutional_chips"):
                        try:
                            chips_by_symbol[sym] = provider.fetch_institutional_chips(
                                sym, start_d, end_d
                            )
                        except Exception as exc:
                            logger.warning(
                                "Failed to fetch institutional chips for %s: %s", sym, exc
                            )
                    if mkt is Market.TW and hasattr(provider, "fetch_margin_balance"):
                        try:
                            margin_by_symbol[sym] = provider.fetch_margin_balance(
                                sym, start_d, end_d
                            )
                        except Exception as exc:
                            logger.warning("Failed to fetch margin balance for %s: %s", sym, exc)
            trainer = EnsembleTrainer(
                storage=storage,
                config=TrainingConfig(target_mode=target_mode, val_dates=val_dates),
            )
            res = trainer.train_from_panel(
                market=mkt,
                panel_by_symbol=panel,  # type: ignore[arg-type]
                benchmark_bars=benchmark_bars,
                chips_by_symbol=chips_by_symbol or None,  # type: ignore[arg-type]
                margin_by_symbol=margin_by_symbol or None,  # type: ignore[arg-type]
                vix_bars=vix_bars,  # type: ignore[arg-type]
                tnx_bars=tnx_bars,  # type: ignore[arg-type]
                sector_bars_by_etf=sector_bars_by_etf or None,  # type: ignore[arg-type]
                version=version,
            )
            status_tag = "[green]PROMOTED[/green]" if res.promoted else "[yellow]REJECTED[/yellow]"
            console.print(
                f"{status_tag} {mkt.value} version={res.version} "
                f"oos_ic_5d={res.report.oos_ic_5d:.4f} "
                f"oos_brier_5d={res.report.oos_brier_5d:.4f} "
                f"oos_acc_5d={res.report.oos_accuracy_5d:.2%}"
            )
            if res.rejection_reasons:
                console.print(f"Rejection reasons: {', '.join(res.rejection_reasons)}")
        else:
            runner = ColabTrainingRunner()
            output_dir = Path(cfg.workspace_root)
            env = {"FINMIND_TOKEN": cfg.finmind_token} if cfg.finmind_token else None
            try:
                colab_res = runner.run(
                    market=mkt,
                    gpu=gpu,
                    output_dir=output_dir,
                    version=version,
                    timeout_seconds=timeout_seconds,
                    lookback_days=lookback_days,
                    symbols=symbols,
                    env=env,
                    dry_run=dry_run,
                    target_mode=target_mode,
                    val_dates=val_dates,
                    auth=resolved_colab_auth,
                )
            except ValueError as exc:
                console.print(f"[red]Error:[/red] {exc}")
                raise typer.Exit(code=1) from exc
            if dry_run:
                console.print(f"[cyan]Dry-run Colab plan ({mkt.value}, GPU={gpu}):[/cyan]")
                for cmd in colab_res.commands:
                    redacted: list[str] = []
                    mask_next = False
                    for part in cmd:
                        if mask_next:
                            key, sep, _ = part.partition("=")
                            redacted.append(f"{key}=***" if sep else "***")
                            mask_next = False
                        elif part == "--env":
                            redacted.append(part)
                            mask_next = True
                        else:
                            redacted.append(part)
                    console.print("  " + " ".join(redacted))
            else:
                bundle_files = {
                    fname: (colab_res.local_artifact_dir / fname).read_bytes()
                    for fname in REQUIRED_ARTIFACT_FILES
                }
                store = ArtifactStore(storage)
                store.save_bundle(mkt, colab_res.version, bundle_files)
                report = WalkForwardReport.model_validate_json(
                    bundle_files["walkforward_report.json"].decode("utf-8")
                )
                promoted, reasons = store.promote_version(mkt, colab_res.version, report)
                status_tag = "[green]PROMOTED[/green]" if promoted else "[yellow]REJECTED[/yellow]"
                console.print(
                    f"[green]Colab training finished[/green] {mkt.value} "
                    f"session={colab_res.session_name} "
                    f"output={colab_res.local_artifact_dir} "
                    f"status={status_tag} version={colab_res.version}"
                )
                if reasons:
                    console.print(f"Rejection reasons: {', '.join(reasons)}")


@app.command("report")
def journal_report(
    market: str = typer.Option(..., "--market", "-m", help="Market: tw or us."),
    on_date: str | None = typer.Option(
        None, "--date", help="As-of date YYYY-MM-DD (default today)."
    ),
    window: int = typer.Option(
        20, "--window", help="Rolling trading-day window for performance & drift."
    ),
) -> None:
    """Display rolling prediction performance and model drift status from SQLite journal."""
    mkt = _parse_market(market)
    as_of = date.fromisoformat(on_date) if on_date else date.today()
    cfg = _settings()
    storage = cfg.build_storage()

    if isinstance(storage, LocalStorage):
        journal = PredictionJournal(storage.root / JOURNAL_STORAGE_KEY)
        drift = journal.compute_drift_report(
            market=mkt, as_of_date=as_of, window_trading_days=window
        )
    else:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="stockpulse_report_") as tmp:
            journal = PredictionJournal(Path(tmp) / "journal.db")
            journal.pull_from_storage(storage, JOURNAL_STORAGE_KEY)
            drift = journal.compute_drift_report(
                market=mkt, as_of_date=as_of, window_trading_days=window
            )

    table = Table(title=f"StockPulse Drift Report ({mkt.value} @ {as_of.isoformat()})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Window (trading days)", str(drift.window_trading_days))
    table.add_row("Settled 1d / 5d samples", f"{drift.sample_count_1d} / {drift.sample_count_5d}")
    table.add_row(
        "Hit rate 1d",
        f"{drift.hit_rate_1d:.2%}" if drift.hit_rate_1d is not None else "N/A",
    )
    table.add_row(
        "Hit rate 5d",
        f"{drift.hit_rate_5d:.2%}" if drift.hit_rate_5d is not None else "N/A",
    )
    table.add_row(
        "Brier score 5d",
        f"{drift.brier_score_5d:.4f}" if drift.brier_score_5d is not None else "N/A",
    )
    table.add_row("Spearman IC 5d", f"{drift.ic_5d:.4f}" if drift.ic_5d is not None else "N/A")
    status_str = (
        "INSUFFICIENT_DATA"
        if drift.insufficient_data
        else ("DRIFT_DETECTED" if drift.drift_detected else "HEALTHY")
    )
    table.add_row("Status", status_str)
    console.print(table)
    if drift.recommendation_banner:
        console.print(f"[bold yellow]{drift.recommendation_banner}[/bold yellow]")

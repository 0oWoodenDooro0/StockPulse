from __future__ import annotations

import typer

app = typer.Typer(
    name="stockcli",
    help="StockPulse CLI: Taiwan (XTAI) Auction Market & Orderflow intraday engine.",
    no_args_is_help=True,
)

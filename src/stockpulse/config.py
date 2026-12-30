from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_TW_SYMBOL_RE = re.compile(r"^[0-9A-Z]+$")


class StrategyMode(StrEnum):
    """Supported execution strategy modes."""

    SWING = "swing"
    INTRADAY = "intraday"


def normalize_tw_symbol(symbol: str) -> str:
    """Normalize and validate a Taiwan equity/ETF ticker symbol (e.g. '2330', '00631L')."""
    cleaned = symbol.strip().upper()
    if not cleaned or not _TW_SYMBOL_RE.match(cleaned):
        raise ValueError(f"Invalid Taiwan symbol: {symbol!r}")
    return cleaned


def dedupe_tw_symbols(symbols: Sequence[str]) -> list[str]:
    """Normalize and deduplicate Taiwan equity symbols while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for raw in symbols:
        sym = normalize_tw_symbol(raw)
        if sym not in seen:
            seen.add(sym)
            result.append(sym)
    return result


class AppSettings(BaseSettings):
    """Environment-only application configuration (zero YAML config files)."""

    model_config = SettingsConfigDict(
        env_prefix="STOCKPULSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    strategy_mode: StrategyMode = StrategyMode.INTRADAY
    fugle_api_key: str = ""
    discord_webhook_url: str = ""
    data_dir: Path = Path(".data")
    symbols: str = "2303,2609,2337,2618,2356"
    candidate_symbols: str = (
        "0050,2303,2609,2337,2618,2356,3481,2353,1605,2324,2409,2610,2884,2891,2887"
    )
    auto_select_symbols: bool = True

    account_equity: Decimal = Field(default=Decimal("100000"), gt=Decimal("0"))
    broker_fee_discount: Decimal = Field(
        default=Decimal("0.28"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    allow_short: bool = True
    allow_odd_lot: bool = False
    odd_lot_min_commission: Decimal = Field(default=Decimal("1"), ge=Decimal("0"))

    intraday_risk_pct: Decimal = Field(
        default=Decimal("0.01"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    intraday_daily_max_loss_pct: Decimal = Field(
        default=Decimal("0.02"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    enforce_cash_cap: bool = True

    swing_risk_pct: Decimal = Field(
        default=Decimal("0.01"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    swing_max_positions: int = Field(default=3, ge=1)
    swing_max_drawdown_pct: Decimal = Field(
        default=Decimal("0.06"),
        gt=Decimal("0"),
        le=Decimal("1"),
    )
    swing_profile_days: int = Field(default=5, ge=1)

    fugle_rest_rpm: int = Field(default=50, ge=1, le=60)
    fugle_ws_max_symbols: int = Field(default=5, ge=1, le=5)

    pre_market_lead_minutes: int = Field(default=10, ge=0, le=120)
    post_close_grace_minutes: int = Field(default=1, ge=0, le=30)

    @field_validator(
        "account_equity",
        "broker_fee_discount",
        "intraday_risk_pct",
        "intraday_daily_max_loss_pct",
        "odd_lot_min_commission",
        "swing_risk_pct",
        "swing_max_drawdown_pct",
    )
    @classmethod
    def _must_be_finite(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError(f"Expected finite Decimal, got {value!r}")
        return value

    @model_validator(mode="after")
    def _apply_mode_defaults(self) -> AppSettings:
        """Preserve ADR-0005 odd-lot default in opt-in swing mode unless explicitly overridden."""
        if (
            self.strategy_mode is StrategyMode.SWING
            and "allow_odd_lot" not in self.model_fields_set
        ):
            # Use object.__setattr__ so model_fields_set still reflects explicit user overrides.
            object.__setattr__(self, "allow_odd_lot", True)
        return self

    @property
    def symbol_list(self) -> list[str]:
        """Return deduplicated normalized Taiwan symbols preserving order."""
        return dedupe_tw_symbols([raw for raw in self.symbols.split(",") if raw.strip()])

    @property
    def candidate_symbol_list(self) -> list[str]:
        """Return deduplicated candidate symbols for daily pre-market screening."""
        return dedupe_tw_symbols(
            [raw for raw in self.candidate_symbols.split(",") if raw.strip()]
        )

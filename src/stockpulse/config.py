from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from stockpulse.storage import GcsStorage, LocalStorage, StorageBackend

WATCHLIST_KEY = "config/watchlist.yaml"
PORTFOLIO_KEY = "config/portfolio.yaml"
RISK_KEY = "config/risk.yaml"


class Market(StrEnum):
    TW = "TW"
    US = "US"

    @property
    def default_currency(self) -> str:
        return "TWD" if self is Market.TW else "USD"

    @property
    def timezone_name(self) -> str:
        return "Asia/Taipei" if self is Market.TW else "America/New_York"

    @property
    def calendar_code(self) -> str:
        return "XTAI" if self is Market.TW else "XNYS"


def normalize_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    if not cleaned:
        raise ValueError("Symbol must be non-empty")
    return cleaned


class WatchlistItem(BaseModel):
    symbol: str
    name: str = ""
    exchange: str = ""

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        return normalize_symbol(value)


class MarketWatchlist(BaseModel):
    benchmark: str
    symbols: list[WatchlistItem] = Field(default_factory=list)

    @field_validator("symbols")
    @classmethod
    def _deduplicate(cls, items: list[WatchlistItem]) -> list[WatchlistItem]:
        seen: set[str] = set()
        unique: list[WatchlistItem] = []
        for item in items:
            if item.symbol not in seen:
                seen.add(item.symbol)
                unique.append(item)
        return unique


class WatchlistConfig(BaseModel):
    tw: MarketWatchlist = Field(default_factory=lambda: MarketWatchlist(benchmark="^TWII"))
    us: MarketWatchlist = Field(default_factory=lambda: MarketWatchlist(benchmark="^GSPC"))

    def for_market(self, market: Market) -> MarketWatchlist:
        return self.tw if market is Market.TW else self.us

    @classmethod
    def from_symbols(
        cls,
        tw: list[str] | None = None,
        us: list[str] | None = None,
    ) -> WatchlistConfig:
        return cls(
            tw=MarketWatchlist(
                benchmark="^TWII",
                symbols=[WatchlistItem(symbol=s, exchange="TWSE") for s in (tw or [])],
            ),
            us=MarketWatchlist(
                benchmark="^GSPC",
                symbols=[WatchlistItem(symbol=s) for s in (us or [])],
            ),
        )


class HoldingPosition(BaseModel):
    market: Market
    symbol: str
    name: str = ""
    shares: Decimal = Field(gt=Decimal("0"))
    avg_cost: Decimal = Field(ge=Decimal("0"))
    total_cost: Decimal = Field(ge=Decimal("0"))
    peak_price: Decimal | None = None
    currency: str = ""

    @field_validator("symbol")
    @classmethod
    def _norm_symbol(cls, value: str) -> str:
        return normalize_symbol(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _norm_currency(cls, value: str | None) -> str:
        return (value or "").strip().upper()

    def model_post_init(self, __context: object) -> None:
        if not self.currency:
            self.currency = self.market.default_currency


class PortfolioConfig(BaseModel):
    holdings: list[HoldingPosition] = Field(default_factory=list)

    def find(self, market: Market, symbol: str) -> HoldingPosition | None:
        norm = normalize_symbol(symbol)
        for holding in self.holdings:
            if holding.market is market and holding.symbol == norm:
                return holding
        return None


def _validate_stop_threshold(value: Decimal) -> Decimal:
    if not value.is_finite() or value >= Decimal("0") or value <= Decimal("-1"):
        raise ValueError("Stop thresholds must be strictly between -1 and 0")
    return value


def _validate_position_weight(value: Decimal) -> Decimal:
    if not value.is_finite() or value <= Decimal("0") or value > Decimal("1"):
        raise ValueError("max_position_weight must be in (0, 1]")
    return value


class RiskRule(BaseModel):
    stop_loss_pct: Decimal = Decimal("-0.08")
    trailing_stop_pct: Decimal = Decimal("-0.06")
    max_position_weight: Decimal = Decimal("0.25")

    @field_validator("stop_loss_pct", "trailing_stop_pct")
    @classmethod
    def _must_be_negative(cls, value: Decimal) -> Decimal:
        return _validate_stop_threshold(value)

    @field_validator("max_position_weight")
    @classmethod
    def _valid_weight(cls, value: Decimal) -> Decimal:
        return _validate_position_weight(value)


class RiskRuleOverride(BaseModel):
    stop_loss_pct: Decimal | None = None
    trailing_stop_pct: Decimal | None = None
    max_position_weight: Decimal | None = None

    @field_validator("stop_loss_pct", "trailing_stop_pct")
    @classmethod
    def _must_be_negative(cls, value: Decimal | None) -> Decimal | None:
        return _validate_stop_threshold(value) if value is not None else None

    @field_validator("max_position_weight")
    @classmethod
    def _valid_weight(cls, value: Decimal | None) -> Decimal | None:
        return _validate_position_weight(value) if value is not None else None


class RiskConfig(BaseModel):
    defaults: RiskRule = Field(default_factory=RiskRule)
    overrides: dict[str, RiskRuleOverride] = Field(default_factory=dict)

    @field_validator("overrides")
    @classmethod
    def _normalize_override_keys(
        cls, value: dict[str, RiskRuleOverride]
    ) -> dict[str, RiskRuleOverride]:
        normalized: dict[str, RiskRuleOverride] = {}
        for raw_key, override in value.items():
            market_part, sep, symbol_part = raw_key.partition(":")
            if not sep:
                raise ValueError(
                    f"Risk override key must be '<MARKET>:<SYMBOL>', got {raw_key!r}"
                )
            mkt = Market(market_part.strip().upper())
            sym = normalize_symbol(symbol_part)
            norm_key = f"{mkt.value}:{sym}"
            if norm_key in normalized:
                raise ValueError(
                    f"Duplicate risk override key after normalization: {norm_key!r}"
                )
            normalized[norm_key] = override
        return normalized

    def rule_for(self, market: Market, symbol: str) -> RiskRule:
        key = f"{market.value}:{normalize_symbol(symbol)}"
        override = self.overrides.get(key)
        if override is None:
            return self.defaults
        updates = override.model_dump(exclude_none=True)
        if not updates:
            return self.defaults
        return self.defaults.model_copy(update=updates)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="STOCKPULSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    storage_backend: Literal["local", "gcs"] = "local"
    workspace_root: Path = Path(".")
    data_dir: Path = Path(".data")
    config_dir: Path = Path("config")
    gcs_bucket: str = ""
    gcs_prefix: str = "stockpulse"

    finmind_token: str = ""
    gemini_api_key: str = ""
    gemini_news_model: str = "gemini-3.5-flash-lite"
    gemini_synthesis_model: str = "gemini-3.8-flash"
    discord_webhook_url: str = ""
    colab_auth: Literal["oauth2", "adc"] = "oauth2"

    def build_storage(self) -> StorageBackend:
        if self.storage_backend == "gcs":
            return GcsStorage(bucket_name=self.gcs_bucket, prefix=self.gcs_prefix)
        return LocalStorage(self.workspace_root)


def _dump_yaml(data: object) -> str:
    return yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )


def _serialize_decimals(obj: object) -> object:
    if isinstance(obj, Decimal):
        return format(obj.normalize() if obj != 0 else Decimal("0"), "f")
    if isinstance(obj, dict):
        return {k: _serialize_decimals(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_decimals(v) for v in obj]
    return obj


def load_watchlist(storage: StorageBackend, key: str = WATCHLIST_KEY) -> WatchlistConfig:
    if not storage.exists(key):
        return WatchlistConfig()
    raw = yaml.safe_load(storage.read_text(key)) or {}
    return WatchlistConfig.model_validate(raw)


def save_watchlist(
    storage: StorageBackend, config: WatchlistConfig, key: str = WATCHLIST_KEY
) -> None:
    storage.write_text(key, _dump_yaml(config.model_dump(mode="json")))


def load_portfolio(storage: StorageBackend, key: str = PORTFOLIO_KEY) -> PortfolioConfig:
    if not storage.exists(key):
        return PortfolioConfig()
    raw = yaml.safe_load(storage.read_text(key)) or {}
    return PortfolioConfig.model_validate(raw)


def save_portfolio(
    storage: StorageBackend, config: PortfolioConfig, key: str = PORTFOLIO_KEY
) -> None:
    payload = _serialize_decimals(config.model_dump(mode="python"))
    # Convert Market StrEnum values to plain strings for clean YAML output
    for h in payload["holdings"]:  # type: ignore[index]
        h["market"] = str(h["market"])
    storage.write_text(key, _dump_yaml(payload))


def load_risk_config(storage: StorageBackend, key: str = RISK_KEY) -> RiskConfig:
    if not storage.exists(key):
        return RiskConfig()
    raw = yaml.safe_load(storage.read_text(key)) or {}
    return RiskConfig.model_validate(raw)


def save_risk_config(storage: StorageBackend, config: RiskConfig, key: str = RISK_KEY) -> None:
    payload = _serialize_decimals(config.model_dump(mode="python", exclude_none=True))
    storage.write_text(key, _dump_yaml(payload))

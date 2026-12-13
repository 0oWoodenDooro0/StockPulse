from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from stockpulse.config import (
    AppSettings,
    HoldingPosition,
    Market,
    PortfolioConfig,
    RiskConfig,
    WatchlistConfig,
    load_portfolio,
    load_risk_config,
    load_watchlist,
    save_portfolio,
    save_risk_config,
    save_watchlist,
)
from stockpulse.storage import GcsStorage, LocalStorage, sync_storage


class _FakeBlob:
    def __init__(self, store: dict[str, bytes], name: str) -> None:
        self._store = store
        self.name = name

    def exists(self) -> bool:
        return self.name in self._store

    def download_as_bytes(self) -> bytes:
        if self.name not in self._store:
            raise FileNotFoundError(self.name)
        return self._store[self.name]

    def upload_from_string(self, data: bytes | str) -> None:
        self._store[self.name] = data.encode("utf-8") if isinstance(data, str) else data


class _FakeBucket:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self.store, name)

    def list_blobs(self, prefix: str = "") -> list[_FakeBlob]:
        return [
            _FakeBlob(self.store, k) for k in sorted(self.store) if k.startswith(prefix)
        ]


class _FakeGcsClient:
    def __init__(self) -> None:
        self.buckets: dict[str, _FakeBucket] = {}

    def bucket(self, name: str) -> _FakeBucket:
        return self.buckets.setdefault(name, _FakeBucket())


def test_local_storage_round_trip_and_blocks_path_traversal(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)
    assert not storage.exists("config/watchlist.yaml")

    storage.write_text("config/watchlist.yaml", "tw:\n  symbols: []\n")
    assert storage.exists("config/watchlist.yaml")
    assert storage.read_text("config/watchlist.yaml") == "tw:\n  symbols: []\n"
    assert storage.list_keys("config/") == ["config/watchlist.yaml"]

    with pytest.raises(ValueError, match="traversal|outside"):
        storage.read_text("../outside.txt")


def test_gcs_storage_and_sync_between_backends(tmp_path: Path) -> None:
    local = LocalStorage(tmp_path)
    gcs = GcsStorage(bucket_name="my-bucket", prefix="stockpulse", client=_FakeGcsClient())

    local.write_text("config/risk.yaml", "defaults:\n  stop_loss_pct: '-0.08'\n")
    local.write_bytes("artifacts/model.bin", b"\x00\x01\x02")

    synced = sync_storage(local, gcs, ["config/risk.yaml", "artifacts/model.bin", "missing.txt"])
    assert synced == ["config/risk.yaml", "artifacts/model.bin"]
    assert gcs.read_text("config/risk.yaml") == "defaults:\n  stop_loss_pct: '-0.08'\n"
    assert gcs.read_bytes("artifacts/model.bin") == b"\x00\x01\x02"
    assert gcs.list_keys("config/") == ["config/risk.yaml"]


def test_watchlist_portfolio_and_risk_yaml_round_trip(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path)

    watchlist = WatchlistConfig.from_symbols(tw=["2330", " 0050 "], us=["nvda", "NVDA"])
    save_watchlist(storage, watchlist)
    loaded_wl = load_watchlist(storage)
    assert [item.symbol for item in loaded_wl.tw.symbols] == ["2330", "0050"]
    assert [item.symbol for item in loaded_wl.us.symbols] == ["NVDA"]

    portfolio = PortfolioConfig(
        holdings=[
            HoldingPosition(
                market=Market.TW,
                symbol="2330",
                name="台積電",
                shares=Decimal("1000"),
                avg_cost=Decimal("950.25"),
                total_cost=Decimal("950250.00"),
                peak_price=Decimal("1050.50"),
                currency="TWD",
            )
        ]
    )
    save_portfolio(storage, portfolio)
    loaded_pf = load_portfolio(storage)
    assert loaded_pf.holdings[0].shares == Decimal("1000")
    assert loaded_pf.holdings[0].avg_cost == Decimal("950.25")
    assert loaded_pf.holdings[0].total_cost == Decimal("950250.00")

    risk = RiskConfig()
    save_risk_config(storage, risk)
    loaded_risk = load_risk_config(storage)
    assert loaded_risk.rule_for(Market.TW, "2330").stop_loss_pct == Decimal("-0.08")
    assert loaded_risk.rule_for(Market.US, "NVDA").max_position_weight == Decimal("0.25")


def test_risk_config_resolves_symbol_override() -> None:
    risk = RiskConfig.model_validate(
        {
            "defaults": {
                "stop_loss_pct": "-0.08",
                "trailing_stop_pct": "-0.06",
                "max_position_weight": "0.25",
            },
            "overrides": {
                "TW:0050": {
                    "stop_loss_pct": "-0.12",
                    "trailing_stop_pct": "-0.10",
                    "max_position_weight": "0.40",
                }
            },
        }
    )
    assert risk.rule_for(Market.TW, "0050").stop_loss_pct == Decimal("-0.12")
    assert risk.rule_for(Market.TW, "2330").stop_loss_pct == Decimal("-0.08")


def test_risk_config_partial_override_inherits_custom_defaults_and_normalizes_keys(
    tmp_path: Path,
) -> None:
    risk = RiskConfig.model_validate(
        {
            "defaults": {
                "stop_loss_pct": "-0.10",
                "trailing_stop_pct": "-0.05",
                "max_position_weight": "0.20",
            },
            "overrides": {
                "tw:0050": {
                    "stop_loss_pct": "-0.15",
                }
            },
        }
    )
    resolved = risk.rule_for(Market.TW, "0050")
    assert resolved.stop_loss_pct == Decimal("-0.15")
    assert resolved.trailing_stop_pct == Decimal("-0.05")
    assert resolved.max_position_weight == Decimal("0.20")

    storage = LocalStorage(tmp_path)
    save_risk_config(storage, risk)
    reloaded = load_risk_config(storage)
    reloaded_rule = reloaded.rule_for(Market.TW, "0050")
    assert reloaded_rule.stop_loss_pct == Decimal("-0.15")
    assert reloaded_rule.trailing_stop_pct == Decimal("-0.05")
    assert reloaded_rule.max_position_weight == Decimal("0.20")


def test_risk_config_rejects_duplicate_normalized_override_keys() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        RiskConfig.model_validate(
            {
                "overrides": {
                    "tw:0050": {"stop_loss_pct": "-0.10"},
                    "TW:0050": {"stop_loss_pct": "-0.12"},
                }
            }
        )


def test_app_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STOCKPULSE_STORAGE_BACKEND", "gcs")
    monkeypatch.setenv("STOCKPULSE_GCS_BUCKET", "prod-bucket")
    monkeypatch.setenv("STOCKPULSE_GEMINI_NEWS_MODEL", "gemini-3-flash")
    settings = AppSettings(_env_file=None)
    assert settings.storage_backend == "gcs"
    assert settings.gcs_bucket == "prod-bucket"
    assert settings.gemini_news_model == "gemini-3-flash"

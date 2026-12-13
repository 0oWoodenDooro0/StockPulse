from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class StorageBackend(Protocol):
    """Persistence boundary for configs, cached data, artifacts, and journals."""

    def exists(self, key: str) -> bool: ...

    def read_text(self, key: str) -> str: ...

    def write_text(self, key: str, content: str) -> None: ...

    def read_bytes(self, key: str) -> bytes: ...

    def write_bytes(self, key: str, content: bytes) -> None: ...

    def list_keys(self, prefix: str = "") -> list[str]: ...


def _normalize_key(key: str) -> str:
    cleaned = key.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        raise ValueError(f"Invalid storage key (must be relative): {key!r}")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"Path traversal outside storage root is forbidden: {key!r}")
    return "/".join(parts)


class LocalStorage:
    """Atomic filesystem-backed storage scoped strictly to a root directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _resolve(self, key: str) -> Path:
        normalized = _normalize_key(key)
        candidate = (self.root / normalized).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Key resolves outside storage root: {key!r}") from exc
        return candidate

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def read_text(self, key: str) -> str:
        return self._resolve(key).read_text(encoding="utf-8")

    def write_text(self, key: str, content: str) -> None:
        self.write_bytes(key, content.encode("utf-8"))

    def read_bytes(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def write_bytes(self, key: str, content: bytes) -> None:
        target = self._resolve(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_bytes(content)
        tmp.replace(target)

    def list_keys(self, prefix: str = "") -> list[str]:
        norm_prefix = _normalize_key(prefix) if prefix.strip("/") else ""
        if not self.root.exists():
            return []
        keys: list[str] = []
        for path in self.root.rglob("*"):
            if path.is_file() and not path.name.endswith(".tmp"):
                rel = path.relative_to(self.root).as_posix()
                if not norm_prefix or rel.startswith(norm_prefix):
                    keys.append(rel)
        return sorted(keys)


class GcsStorage:
    """Google Cloud Storage backend using an optional injected client for testing."""

    def __init__(
        self,
        bucket_name: str,
        prefix: str = "",
        client: Any | None = None,
    ) -> None:
        if not bucket_name.strip():
            raise ValueError("GCS bucket_name must be non-empty")
        self.bucket_name = bucket_name.strip()
        self.prefix = prefix.strip().strip("/")
        if client is None:
            try:
                from google.cloud import storage as gcs_storage  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "google-cloud-storage is required for GCS backend. "
                    "Install with `uv sync --extra gcs`."
                ) from exc
            client = gcs_storage.Client()
        self._bucket = client.bucket(self.bucket_name)

    def _blob_name(self, key: str) -> str:
        normalized = _normalize_key(key)
        return f"{self.prefix}/{normalized}" if self.prefix else normalized

    def _strip_prefix(self, blob_name: str) -> str:
        if self.prefix and blob_name.startswith(f"{self.prefix}/"):
            return blob_name[len(self.prefix) + 1 :]
        return blob_name

    def exists(self, key: str) -> bool:
        return bool(self._bucket.blob(self._blob_name(key)).exists())

    def read_text(self, key: str) -> str:
        return self.read_bytes(key).decode("utf-8")

    def write_text(self, key: str, content: str) -> None:
        self.write_bytes(key, content.encode("utf-8"))

    def read_bytes(self, key: str) -> bytes:
        return bytes(self._bucket.blob(self._blob_name(key)).download_as_bytes())

    def write_bytes(self, key: str, content: bytes) -> None:
        self._bucket.blob(self._blob_name(key)).upload_from_string(content)

    def list_keys(self, prefix: str = "") -> list[str]:
        norm_prefix = _normalize_key(prefix) if prefix.strip("/") else ""
        full_prefix = (
            f"{self.prefix}/{norm_prefix}"
            if self.prefix and norm_prefix
            else (f"{self.prefix}/" if self.prefix else norm_prefix)
        )
        return sorted(
            self._strip_prefix(blob.name)
            for blob in self._bucket.list_blobs(prefix=full_prefix)
        )


def sync_storage(
    source: StorageBackend,
    dest: StorageBackend,
    keys: Sequence[str],
) -> list[str]:
    """Copy existing keys from source to dest; returns keys actually synced."""
    synced: list[str] = []
    for key in keys:
        if source.exists(key):
            dest.write_bytes(key, source.read_bytes(key))
            synced.append(key)
    return synced

from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stockpulse.config import Market
from stockpulse.training.artifacts import REQUIRED_ARTIFACT_FILES

SUPPORTED_COLAB_GPUS: frozenset[str] = frozenset({"T4", "L4", "G4", "A100", "H100"})
SUPPORTED_COLAB_AUTH_MODES: frozenset[str] = frozenset({"oauth2", "adc"})

COLAB_INSTALL_PACKAGES: tuple[str, ...] = (
    "lightgbm",
    "catboost",
    "onnx",
    "onnxruntime",
    "scikit-learn",
    "yfinance",
    "pandas",
    "pydantic",
    "pydantic-settings",
    "pyyaml",
    "exchange-calendars",
    "httpx",
)


@dataclass(frozen=True, slots=True)
class ColabRunResult:
    """Result of a Colab training session (or dry-run plan)."""

    session_name: str
    gpu: str
    market: Market
    version: str
    commands: list[list[str]] = field(default_factory=list)
    downloaded_files: list[str] = field(default_factory=list)
    dry_run: bool = False
    local_artifact_dir: Path = Path(".")


def _package_stockpulse_source(dest_zip: Path) -> Path:
    """Archive the ``stockpulse`` Python package into ``dest_zip`` for Colab upload."""
    pkg_root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(pkg_root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            arcname = Path("stockpulse") / path.relative_to(pkg_root)
            zf.write(path, arcname.as_posix())
    return dest_zip


class ColabTrainingRunner:
    """Orchestrates remote GPU training via ``google-colab-cli`` with guaranteed teardown."""

    def __init__(
        self,
        command_runner: Callable[[list[str]], Any] | None = None,
        colab_binary: str = "colab",
        auth: str = "oauth2",
    ) -> None:
        self._command_runner = command_runner
        self.colab_binary = colab_binary
        self.auth = auth

    def _default_run(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            cmd,
            check=False,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Colab command failed (exit={proc.returncode}): {' '.join(cmd[:4])}\n{detail}"
            )
        return proc

    def _exec(self, cmd: list[str]) -> Any:
        runner = self._command_runner or self._default_run
        return runner(cmd)

    def _ensure_binary_available(self) -> None:
        if self._command_runner is None and shutil.which(self.colab_binary) is None:
            raise RuntimeError(
                f"Colab CLI binary {self.colab_binary!r} not found on PATH. "
                "Install google-colab-cli (`uv sync --extra train`)."
            )

    def run(
        self,
        market: Market,
        gpu: str = "L4",
        output_dir: Path | str = Path("."),
        version: str | None = None,
        session_name: str | None = None,
        timeout_seconds: int = 1800,
        lookback_days: int = 730,
        symbols: list[str] | None = None,
        env: dict[str, str] | None = None,
        local_script: Path | None = None,
        dry_run: bool = False,
        target_mode: str = "alpha",
        val_dates: int = 20,
        auth: str | None = None,
    ) -> ColabRunResult:
        gpu_norm = gpu.strip().upper()
        if gpu_norm not in SUPPORTED_COLAB_GPUS:
            allowed = ", ".join(sorted(SUPPORTED_COLAB_GPUS))
            raise ValueError(f"Unsupported GPU {gpu!r}. Supported GPUs: {allowed}")
        if val_dates < 5:
            raise ValueError(f"val_dates must be >= 5, got {val_dates}")
        auth_norm = (auth if auth is not None else self.auth).strip().lower()
        if auth_norm not in SUPPORTED_COLAB_AUTH_MODES:
            allowed_auth = ", ".join(sorted(SUPPORTED_COLAB_AUTH_MODES))
            raise ValueError(
                f"Unsupported Colab auth mode {auth_norm!r}. Supported modes: {allowed_auth}"
            )
        cmd_prefix = (
            [self.colab_binary, "--auth", auth_norm]
            if auth_norm != "oauth2"
            else [self.colab_binary]
        )

        if not dry_run:
            self._ensure_binary_available()

        run_version = version or datetime.now(UTC).strftime("v%Y%m%d%H%M%S")
        session = session_name or f"stockpulse-{market.value.lower()}-{run_version}"
        script_path = local_script or Path(__file__).with_name("colab_script.py")
        out_root = Path(output_dir)
        remote_output_root = "/content/output"
        remote_bundle_dir = f"{remote_output_root}/artifacts/{market.value.lower()}/{run_version}"
        local_bundle_dir = out_root / "artifacts" / market.value.lower() / run_version

        with tempfile.TemporaryDirectory() as tmp_dir:
            src_zip_path = _package_stockpulse_source(Path(tmp_dir) / "stockpulse_src.zip")
            wrapper_path = Path(tmp_dir) / "run_colab_train.py"
            script_args = [
                "/content/colab_train.py",
                "--market",
                market.value.lower(),
                "--output-dir",
                remote_output_root,
                "--version",
                run_version,
                "--lookback-days",
                str(lookback_days),
                "--target-mode",
                target_mode,
                "--val-dates",
                str(val_dates),
            ]
            if symbols:
                script_args.extend(["--symbols", ",".join(symbols)])
            wrapper_path.write_text(
                "import os, subprocess, sys, zipfile\n"
                "with zipfile.ZipFile('/content/stockpulse_src.zip', 'r') as zf:\n"
                "    zf.extractall('/content/src')\n"
                "if '/content/src' not in sys.path:\n"
                "    sys.path.insert(0, '/content/src')\n"
                "env = os.environ.copy()\n"
                "prev_pp = env.get('PYTHONPATH', '')\n"
                "env['PYTHONPATH'] = f'/content/src:{prev_pp}' if prev_pp else '/content/src'\n"
                f"cmd = [sys.executable, *{script_args!r}]\n"
                "raise SystemExit(subprocess.call(cmd, env=env))\n",
                encoding="utf-8",
            )

            new_cmd = [*cmd_prefix, "new", "-s", session, "--gpu", gpu_norm]
            install_cmd = [
                *cmd_prefix,
                "install",
                "-s",
                session,
                *COLAB_INSTALL_PACKAGES,
            ]
            upload_src_cmd = [
                *cmd_prefix,
                "upload",
                "-s",
                session,
                str(src_zip_path),
                "/content/stockpulse_src.zip",
            ]
            upload_cmd = [
                *cmd_prefix,
                "upload",
                "-s",
                session,
                str(script_path),
                "/content/colab_train.py",
            ]
            exec_cmd = [
                *cmd_prefix,
                "exec",
                "-s",
                session,
                "-f",
                str(wrapper_path),
                "--timeout",
                str(timeout_seconds),
            ]
            for k, v in sorted((env or {}).items()):
                exec_cmd.extend(["--env", f"{k}={v}"])

            download_cmds = [
                [
                    *cmd_prefix,
                    "download",
                    "-s",
                    session,
                    f"{remote_bundle_dir}/{filename}",
                    str(local_bundle_dir / filename),
                ]
                for filename in REQUIRED_ARTIFACT_FILES
            ]
            stop_cmd = [*cmd_prefix, "stop", "-s", session]

            planned_commands = [
                new_cmd,
                install_cmd,
                upload_src_cmd,
                upload_cmd,
                exec_cmd,
                *download_cmds,
                stop_cmd,
            ]
            if dry_run:
                return ColabRunResult(
                    session_name=session,
                    gpu=gpu_norm,
                    market=market,
                    version=run_version,
                    commands=planned_commands,
                    downloaded_files=[str(local_bundle_dir / f) for f in REQUIRED_ARTIFACT_FILES],
                    dry_run=True,
                    local_artifact_dir=local_bundle_dir,
                )

            local_bundle_dir.mkdir(parents=True, exist_ok=True)
            downloaded: list[str] = []
            self._exec(new_cmd)
            try:
                self._exec(install_cmd)
                self._exec(upload_src_cmd)
                self._exec(upload_cmd)
                self._exec(exec_cmd)
                for dl_cmd, filename in zip(download_cmds, REQUIRED_ARTIFACT_FILES, strict=True):
                    self._exec(dl_cmd)
                    downloaded.append(str(local_bundle_dir / filename))
            finally:
                self._exec(stop_cmd)

            return ColabRunResult(
                session_name=session,
                gpu=gpu_norm,
                market=market,
                version=run_version,
                commands=planned_commands,
                downloaded_files=downloaded,
                dry_run=False,
                local_artifact_dir=local_bundle_dir,
            )

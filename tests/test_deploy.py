from __future__ import annotations

import configparser
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_multistage_lightweight_invariants() -> None:
    dockerfile = ROOT / "Dockerfile"
    assert dockerfile.exists(), "Dockerfile must exist at repository root"
    content = dockerfile.read_text(encoding="utf-8")

    # Multi-stage build using python:3.12-slim and uv
    from_lines = re.findall(r"^FROM\s+.+$", content, flags=re.MULTILINE)
    assert len(from_lines) >= 2, "Dockerfile must use a multi-stage build"
    assert any("python:3.12-slim" in line for line in from_lines)
    assert "ghcr.io/astral-sh/uv" in content

    # Production-only inference + gcs extras, never train/torch/dev
    assert "uv sync" in content
    assert "--frozen" in content
    assert "--no-dev" in content
    assert "--extra inference" in content
    assert "--extra gcs" in content
    assert "torch" not in content.lower()
    assert "--extra train" not in content

    # Runtime OS library for LightGBM / ONNX Runtime
    assert "libgomp1" in content

    # Non-root user, PATH, PYTHONUNBUFFERED, ENTRYPOINT
    assert re.search(r"^USER\s+stockpulse\b", content, flags=re.MULTILINE)
    assert 'PATH="/app/.venv/bin:$PATH"' in content
    assert "PYTHONUNBUFFERED=1" in content
    assert 'ENTRYPOINT ["stockcli"]' in content


def test_dockerignore_excludes_secrets_and_dev_artifacts() -> None:
    dockerignore = ROOT / ".dockerignore"
    assert dockerignore.exists(), ".dockerignore must exist at repository root"
    lines = {
        line.strip()
        for line in dockerignore.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    required_entries = {
        ".git",
        ".venv",
        ".data",
        ".env",
        "tests",
        "docs",
        "config/portfolio.yaml",
        "config/watchlist.yaml",
        "config/risk.yaml",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "*.db",
        "artifacts/",
    }
    missing = required_entries - lines
    assert not missing, f".dockerignore is missing required entries: {sorted(missing)}"


def test_gcp_setup_script_syntax_and_contracts() -> None:
    script = ROOT / "deploy" / "gcp_setup.sh"
    assert script.exists(), "deploy/gcp_setup.sh must exist"
    content = script.read_text(encoding="utf-8")

    # Strict bash header
    assert content.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in content

    # Shell syntax check
    proc = subprocess.run(
        ["bash", "-n", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    # Required env var parameters
    for var in (
        "PROJECT_ID",
        "REGION",
        "GCS_BUCKET",
        "AR_REPO",
        "IMAGE_NAME",
        "SERVICE_ACCOUNT",
        "SCHEDULER_SA",
    ):
        assert var in content, f"Missing parameter {var}"

    # Secret Manager references without hardcoded secret values
    for secret in ("GEMINI_API_KEY", "DISCORD_WEBHOOK_URL", "FINMIND_TOKEN"):
        assert secret in content, f"Missing secret {secret}"
    assert "AIza" not in content
    assert "discord.com/api/webhooks/" not in content

    # Cloud Run Jobs for TW and US
    assert "stockpulse-tw" in content
    assert "stockpulse-us" in content
    assert 'deploy_job "stockpulse-tw" "tw"' in content
    assert 'deploy_job "stockpulse-us" "us"' in content
    assert "run,--market,${market}" in content or "run,--market,tw" in content
    assert "STOCKPULSE_STORAGE_BACKEND=gcs" in content
    assert "STOCKPULSE_GCS_BUCKET=" in content

    # Missing required env vars fails fast with clear error
    missing_env = subprocess.run(
        ["bash", str(script)],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_env.returncode != 0
    assert "PROJECT_ID" in missing_env.stderr

    # Dual-timezone Cloud Scheduler triggers
    assert "0 10 * * 1-5" in content
    assert "Asia/Taipei" in content
    assert "30 10 * * 1-5" in content
    assert "America/New_York" in content


def _parse_systemd_unit(path: Path) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # preserve case for systemd keys
    parser.read(path, encoding="utf-8")
    return parser


def test_systemd_services_and_timers_valid() -> None:
    systemd_dir = ROOT / "deploy" / "systemd"
    expected_schedules = {
        "tw": "Mon..Fri 10:00:00 Asia/Taipei",
        "us": "Mon..Fri 10:30:00 America/New_York",
    }

    for market, expected_calendar in expected_schedules.items():
        service_path = systemd_dir / f"stockpulse-{market}.service"
        timer_path = systemd_dir / f"stockpulse-{market}.timer"
        assert service_path.exists(), f"Missing {service_path}"
        assert timer_path.exists(), f"Missing {timer_path}"

        svc = _parse_systemd_unit(service_path)
        for section in ("Unit", "Service", "Install"):
            assert svc.has_section(section), f"{service_path.name} missing [{section}]"
        assert svc.get("Service", "Type") == "oneshot"
        assert f"run --market {market}" in svc.get("Service", "ExecStart")

        tmr = _parse_systemd_unit(timer_path)
        for section in ("Unit", "Timer", "Install"):
            assert tmr.has_section(section), f"{timer_path.name} missing [{section}]"
        assert tmr.get("Timer", "OnCalendar") == expected_calendar
        assert tmr.get("Timer", "Persistent") == "true"
        assert tmr.get("Install", "WantedBy") == "timers.target"


def test_cli_and_inference_import_without_training_only_deps() -> None:
    """Inference-only Docker runtime (--extra inference --extra gcs) lacks onnx & torch."""
    import sys

    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        root = name.split('.')[0]\n"
        "        if root in ('onnx', 'torch', 'google_colab_cli'):\n"
        "            raise ModuleNotFoundError(f'Blocked: {name}', name=name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import stockpulse.cli\n"
        "import stockpulse.inference\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Inference-only import failed:\n{proc.stderr}"
    assert "OK" in proc.stdout



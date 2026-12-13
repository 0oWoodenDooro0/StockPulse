# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install third-party production dependencies first for better layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra inference --extra gcs

# Copy application source and install the project package into /app/.venv
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra inference --extra gcs


FROM python:3.12-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system stockpulse \
    && useradd --system --gid stockpulse --create-home stockpulse

WORKDIR /app

COPY --from=builder --chown=stockpulse:stockpulse /app/.venv /app/.venv
COPY --from=builder --chown=stockpulse:stockpulse /app/src /app/src
COPY --chown=stockpulse:stockpulse config/watchlist.example.yaml config/risk.example.yaml ./config/

USER stockpulse

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["stockcli"]

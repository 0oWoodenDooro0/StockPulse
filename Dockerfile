# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim AS runtime

RUN groupadd --system stockpulse \
    && useradd --system --gid stockpulse --create-home stockpulse

WORKDIR /app

COPY --from=builder --chown=stockpulse:stockpulse /app/.venv /app/.venv
COPY --from=builder --chown=stockpulse:stockpulse /app/src /app/src

RUN mkdir -p /app/.data && chown stockpulse:stockpulse /app/.data

USER stockpulse

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Taipei

ENTRYPOINT ["stockcli"]
CMD ["serve"]

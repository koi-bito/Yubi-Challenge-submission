FROM python:3.13.3-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    YUBI_DATA_DIR=/app/data \
    YUBI_OUTPUT_DIR=/app/outputs

WORKDIR /app

# Install strictly pinned production dependencies from uv.lock (no dev tools)
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable

COPY data/ ./data/
COPY tests/ ./tests/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/outputs \
    && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["/app/.venv/bin/yubi-pms"]

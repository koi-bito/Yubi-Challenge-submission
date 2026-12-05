FROM python:3.13.3-slim-bookworm@sha256:56a11364ffe0fee3bd60af6d6d5209eba8a99c2c16dc4c7c5861dc06261503cc AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f /uv /uvx /bin/

ARG SOURCE_DATE_EPOCH=1735689600

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} \
    YUBI_DATA_DIR=/app/data \
    YUBI_OUTPUT_DIR=/app/outputs

WORKDIR /app

# Create appuser cleanly before app layers for deterministic ownership & layer hygiene
RUN useradd --no-log-init --create-home --shell /bin/bash appuser \
    && mkdir -p /app/outputs \
    && chown -R appuser:appuser /app

COPY --chown=appuser:appuser pyproject.toml uv.lock README.md ./
COPY --chown=appuser:appuser src/ ./src/

FROM base AS test
# Test stage includes dev dependencies (pytest, hypothesis) for containerized `make test`
RUN uv sync --frozen --no-editable --no-cache \
    && chown -R appuser:appuser /app/.venv
COPY --chown=appuser:appuser data/ ./data/
COPY --chown=appuser:appuser tests/ ./tests/
USER appuser
ENTRYPOINT ["/app/.venv/bin/pytest"]

FROM base AS runtime
# Runtime stage installs strictly pinned production dependencies from uv.lock (no dev tools, deterministic)
RUN uv sync --frozen --no-dev --no-editable --no-cache \
    && rm -rf /root/.cache /tmp/* \
    && python3 -c "import pathlib; [p.unlink() for p in pathlib.Path('/app/.venv').rglob('uv_cache.json')]; [r.write_text('\n'.join(l for l in r.read_text().splitlines() if 'uv_cache.json' not in l) + '\n') for r in pathlib.Path('/app/.venv').rglob('RECORD')]" \
    && chown -R appuser:appuser /app/.venv \
    && find /app -exec touch -h -d "@${SOURCE_DATE_EPOCH}" {} +

COPY --chown=appuser:appuser data/ ./data/

USER appuser

ENTRYPOINT ["/app/.venv/bin/yubi-pms"]

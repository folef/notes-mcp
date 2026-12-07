# Build stage: install locked dependencies with uv
# Base images pinned by digest; bump both together (docker buildx imagetools inspect <tag>).
FROM ghcr.io/astral-sh/uv:python3.14-trixie-slim@sha256:5a81133c178ad30d16e45cf046d3ae4f28ca050d2858cdee8dd2a7b4cc83024e AS builder
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# Runtime stage
FROM python:3.14-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ripgrep \
    && rm -rf /var/lib/apt/lists/*

# Runs as fixed UID 1000. Bind-mounted /repo and /data must be writable by
# UID 1000. /data holds OAuth state (signing secret, client registrations,
# owner pin). The root filesystem can be read-only; git's askpass helper
# needs an exec-able /tmp (see docker-compose.yml).
RUN useradd --uid 1000 --create-home notes \
    && mkdir /repo /data && chown notes:notes /repo /data

COPY --from=builder --chown=notes:notes /app /app
ENV PATH="/app/.venv/bin:$PATH" \
    NOTES_REPO_PATH=/repo \
    OAUTH_STATE_DIR=/data \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8000

USER notes
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["notes-mcp"]

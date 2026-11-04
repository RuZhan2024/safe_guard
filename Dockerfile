# Safe Guard: one image serving the API and the built web app from the same origin.
# Build: docker build -t safe-guard .      Run: see compose.yaml and docs/runbook.md

# ---------------------------------------------------------------- web app
FROM node:24-slim AS web
WORKDIR /src/apps/web
COPY apps/web/package.json apps/web/package-lock.json ./
RUN npm ci
COPY apps/web ./
COPY configs/pose.yaml /src/configs/pose.yaml
# MediaPipe wasm from node_modules + the pose model (downloaded, sha256-checked)
RUN node scripts/assets.mjs && npm run build

# ---------------------------------------------------------------- API
FROM python:3.12-slim AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
RUN pip install --no-cache-dir uv
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
COPY packages/core packages/core
# The ML package is a workspace member: its metadata is needed to read the lock file,
# but it is not installed (no PyTorch in this image).
COPY packages/ml/pyproject.toml packages/ml/pyproject.toml
COPY apps/api apps/api
RUN uv sync --locked --no-dev --package safe-guard-api --no-editable

COPY models models
COPY configs/datasets/replay.yaml configs/datasets/replay.yaml
COPY --from=web /src/apps/web/dist web

RUN useradd --create-home --uid 10001 safeguard \
    && mkdir -p data && chown safeguard data
USER safeguard

ENV PATH="/app/.venv/bin:$PATH" \
    SG_ENV=production \
    SG_WEB_DIST=/app/web \
    SG_MODEL_BUNDLE_PATH=/app/models \
    SG_REPLAY_CLIPS_DIR=/app/data/replay_clips
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health', timeout=4)"
CMD ["python", "-m", "safe_guard_api", "--host", "0.0.0.0"]

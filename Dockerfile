# CPU-only image for the API + web UI. Works on Hugging Face Spaces (Docker SDK, port 7860).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    DATA_DIR=/data \
    COST_LOG_PATH=/data/logs/costs.jsonl \
    PORT=7860 \
    WARM_MODELS=1

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
RUN useradd -m -u 1000 user && mkdir -p /data /app && chown -R user /data /app
USER user
WORKDIR /app

COPY --chown=user pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY --chown=user src ./src
RUN uv sync --locked --no-dev

# Bake the drift-metric weights into the image so the first request isn't slow.
RUN uv run --no-sync python -c "from driftless.drift import _load_models; _load_models()"

EXPOSE 7860
CMD ["sh", "-c", "uv run --no-sync uvicorn driftless.api:app --host 0.0.0.0 --port ${PORT}"]

SUITE ?= all
N ?= 16
MAX_COST ?= 2

.PHONY: install test lint eval api mcp

install:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check src tests evals
	uv run mypy src evals

eval:
	uv run python -m evals.run --suite $(SUITE) --n $(N) --max-cost $(MAX_COST)

api:
	uv run uvicorn driftless.api:app --reload --port 8000

mcp:
	uv run python -m driftless.mcp_server

# AGENTS.md — Driftless (Codex)

You are the implementer for Driftless. Read `PLAN.md` first: it has the definition of done and the parts. Each task you receive is one Part; build only that Part and open one PR for it. Claude reviews every PR.

## Rules
- Function signatures in `src/driftless/*.py` stubs are a contract. Don't change them without updating `PLAN.md` and explaining why in the PR description.
- Never call paid APIs (BFL, Anthropic) in tests or during your task. Mock them (`pytest-mock`, `respx`). Paid calls run only in GitHub Actions workflows triggered manually by the owner.
- All config through `config.py` (pydantic-settings). No hardcoded keys.
- `drift.py` must run on CPU: lazy-load DINOv2-small and LPIPS once, resize to max side 1024 before scoring.
- Log every paid call (model, resolution, cost) to `logs/costs.jsonl`.
- Python 3.11+, type hints everywhere, ruff-clean, mypy-clean.

## Before opening a PR
```bash
uv sync
make lint
make test
```
Both must pass. In the PR description list: what changed, any deviation from the Part prompt and why, and anything you couldn't verify.

## Addressing review comments
Fix each comment in a new commit on the same branch. Reply to each comment with what you changed or why you disagree.

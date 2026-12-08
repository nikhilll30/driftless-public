# CLAUDE.md — Driftless

Your role on this repo is **planner and reviewer**. Codex implements each Part (see `PLAN.md`) and opens a PR; you review it.

## Reviewing a PR
1. Read the Part prompt it was built from and the PR description.
2. Check out the branch, run `uv sync && make lint test`.
3. Check against the Part's acceptance criteria and the stub contracts.
4. Look specifically for: real API calls in tests, hardcoded secrets, swallowed errors, missing retries/timeouts on network calls, drift metrics computed on mismatched image sizes, untested branches in the agent loop.
5. Post review comments on the PR (severity: high / med / low). Give the owner a short fix prompt for Codex if anything is high or med.

## Commands
```bash
uv sync
make test
make lint
```

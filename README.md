# Driftless

**Measure and repair drift in image edits.**

Multi-turn image editing models take unwanted liberties: ask for a red jacket and the lighting, the face, or the background quietly change too, and the drift compounds turn after turn. Driftless uses FLUX 3 Image Klein to edit images from plain-language instructions. It measures changes outside the edit region and can repair them. In the evaluation below, the guard repaired 2 of 16 single edits and 1 of 30 chain turns, though raw Klein preserved more outside the edit overall.

**About $0.008 per edit.** The first full three-suite eval cost $1.05 including building the dataset, and runs are hard-capped at $2.

<!-- RESULTS:START -->
![Five-turn guarded edit chain](docs/demo.gif)

**First full eval (2026-12-06, run 47712102006).** 16 seeded images, suites A to C. All paid calls together, including building the dataset, cost **$1.05**. That was $1.02 on Klein (113 calls) and $0.03 on Haiku (138 calls), about **$0.008 per edit**.

| Suite | Mode | N | Followed | Judge score | LPIPS outside box (mean) | Pixel-identical outside | $/edit | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A · box edits | raw Klein | 16 | 100% | 8.0 | 0.0059 | 19% | 0.009 | 12 s |
| B · instruction only | raw Klein | 16 | 100% | 8.6 | 0.0007 | 44% | 0.009 | 10 s |
| B · instruction only | Driftless | 16 | 100% | 8.1 | 0.0088 | 19% | 0.010 | 13 s |
| C · 5-turn chains | raw Klein | 30 | 100% | 8.3 | 0.0001 | 77% | 0.007 | 9 s |
| C · 5-turn chains | Driftless | 30 | 100% | 8.0 | 0.0049 | 50% | 0.008 | 11 s |

**What this says:** FLUX 3 Klein already drifts very little on its own. On this dataset, raw unboxed edits drifted less than the guarded pipeline, and identity held up across chains (mean DINO similarity to the original image ≈ 0.96 in both modes). The guard stays useful as a safety net: it repaired 2 of 16 B edits and 1 of 30 C turns that leaked. But the main win here is cost, not drift. Full tables and every image are in [`evals/results/report.html`](evals/results/report.html).
<!-- RESULTS:END -->

## How it works

```
upload ─▶ propose box (Haiku) ─▶ Klein edit ─▶ local drift metrics (free)
                                                   │
                     drift outside box? ── yes ──▶ feathered repair (outside pixels identical)
                                                   │
                                              judge (Haiku) ─▶ accept
                                                   │ no
                              rewrite prompt ◀─────┘  (≤3 retries, new seed each time)
```

- **Edit model:** FLUX 3 Image Klein (BFL API), capped at about 1 MP so every call is in the cheapest tier.
- **Judge, box proposer, prompt rewriter:** Claude Haiku 5.5 with JSON-schema structured outputs, 768px images, low effort.
- **Drift metrics (local, CPU):** DINOv2 identity similarity, plus LPIPS, SSIM and exact pixel identity outside the edited box.
- **Repair:** if a raw edit leaks outside its box, the box is blended back onto the original with a soft feathered edge. Outside pixels stay bit-identical, and the drifted raw edit is not sent to the judge, which saves a paid call.
- **Cache:** every paid call is content-addressed, so re-running an identical eval costs nothing.
- **Orchestration:** LangGraph. **Interfaces:** FastAPI + web UI, MCP server.

### Where the money goes

| | Before | Now |
|---|---|---|
| Judge model | Sonnet 5.5 at 1568px ($2/$10 per M tokens) | Haiku 5.5 at 768px ($0.10/$0.50 per M tokens) |
| Judge calls per drifted attempt | 2 (raw + repair) | 1 (repair only) |
| Typical guarded edit | ≈ $0.03–0.05 | ≈ $0.01 (Klein ≈ $0.009 + Haiku < $0.001) |
| Full eval run | ≈ $25–40 (50 images, 650 turns) | ≈ $1.50, capped at $2 (16 images, 6 chains) |
| Re-running the same eval | full price | $0 (cache) |
| Hosting | AWS App Runner (≈ $5+/month) | Hugging Face Spaces free CPU |

## Try it

**Web UI / API**

```bash
uv sync --locked
cp .env.example .env   # add BFL_API_KEY and ANTHROPIC_API_KEY
make api               # http://localhost:8000
```

Or `docker compose up`. The live demo runs on Google Cloud Run and scales to zero (**Actions → Deploy to Cloud Run**; one-time setup in `scripts/gcp_setup.sh`).
Public deployments are protected by `DAILY_BUDGET_USD` (default $1/day) and `ACCESS_CODE`,
which guards every session, history and image route (the Cloud Run deploy refuses to run
without it). Session ids carry 128 random bits.

| Endpoint | |
|---|---|
| `POST /sessions` `{"image": "<base64 or data URL>"}` | start a session (image is downscaled to 1024px) |
| `POST /sessions/{id}/edit` `{"instruction": "...", "use_guard": true}` | run one edit turn |
| `GET /sessions/{id}` | history with drift scores, verdicts, costs and image URLs |

**MCP server** (Claude Desktop, Claude Code and other clients)

```json
{"mcpServers": {"driftless": {"command": "uv", "args": ["run", "--directory", "/path/to/driftless", "python", "-m", "driftless.mcp_server"]}}}
```

Tools: `start_session`, `edit_image`, `get_session_history`.

## Evals

Three suites compare raw Klein against Driftless on a fixed, seeded synthetic dataset:
- **A:** native box edits. Is drift outside the box really zero?
- **B:** instruction-only edits, raw Klein vs Driftless.
- **C:** five-turn edit chains, identity and style retention per turn.

Run them from the GitHub app: **Actions → Run evals → Run workflow** (defaults: all suites,
16 cases, 6 chains, $2 cap). The first run builds the dataset (about $0.15). Results go to
the run summary, `evals/results/` ([`report.html`](evals/results/report.html) is a self-contained
mobile report) and the run's artifact. Paid calls only ever run in this owner-triggered
workflow. Tests are fully offline.

CLI equivalent: `uv run python -m evals.run --suite all --n 16 --chain-n 6 --max-cost 2`.

## Development

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
make lint
make test
```

Tests block network access and replace pretrained weights with deterministic stand-ins.
See [`PLAN.md`](PLAN.md) for the design contract and [the API notes](docs/bfl-api-notes.md)
for BFL request formats and pricing.

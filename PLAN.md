# Driftless — Plan

**One-liner:** An agent that makes multi-turn image edits without drift. It turns vague instructions into tight bounding-box edits on FLUX 3 Image Klein, judges every result with a vision model plus drift metrics, and retries until the edit is right and the rest of the image is untouched.

**Why it matters:** "Edits drift over turns" is the #1 complaint about image models right now. Driftless measures that drift and reduces it, with evals to prove it.

---

## Definition of done

### Core (`src/driftless/`)
- [ ] `klein.py`: BFL API client for FLUX 3 Image Klein (edit + generate), with retries, timeouts, per-call cost logging
- [ ] `drift.py`: DINOv2 global similarity + LPIPS outside the edit region + SSIM; CPU only
- [ ] `judge.py`: Claude vision judge that returns `followed`, a 1–10 score, and a reason (structured output)
- [ ] `judge.py` `propose_bbox()`: Claude vision proposes a bounding box from a natural-language instruction
- [ ] `agent.py`: LangGraph loop of propose_bbox → edit → judge + drift → accept / retry (max 3) → next turn
- [ ] `storage.py`: local folder store; S3 presigned URLs when the API needs a public link
- [ ] `config.py`: pydantic-settings, `.env`

### Evals (`evals/`)
- [ ] 50 test images (portraits, products, scenes), CC0 / Unsplash, with `manifest.jsonl` of instructions
- [ ] Suite A: bbox edits. Is drift outside the box really zero? (tests BFL's "pixel-perfect" claim)
- [ ] Suite B: instruction-only edits, raw Klein vs Driftless
- [ ] Suite C: 5-turn edit chains, identity/style retention per turn
- [ ] `make eval` reproduces everything; results go to `evals/results/*.json` + `results.md` table
- [ ] Cost per suite reported

### Interfaces
- [ ] FastAPI: `POST /sessions`, `POST /sessions/{id}/edit`, `GET /sessions/{id}`
- [ ] MCP server: tools `start_session`, `edit_image`, `get_session_history`
- [ ] Web UI: upload → instruct → timeline of turns with drift scores and before/after slider

### Engineering
- [ ] pytest (API calls mocked), ruff, mypy
- [ ] GitHub Actions CI: lint + tests on push
- [ ] Dockerfile + docker-compose
- [ ] Structured JSON logging

### Ship
- [ ] Deployed on a free Hugging Face Space (replaces AWS App Runner; see cost redesign)
- [ ] README: hook results table first, architecture diagram, gallery, how to run, cost notes
- [ ] Demo GIF

### Explicitly out of scope
User accounts, fine-tuning, batch jobs, local GPU inference.

---

## Who builds what

**Codex builds. Claude plans and reviews.** Each part is one PR: Claude writes the Part prompt, Codex implements it and opens a PR, Claude reviews the diff and runs tests, Codex fixes, the owner merges. Interfaces in `src/driftless/*.py` stubs are the contract; signature changes must update this file.

Workflow is phone-first: paid API calls (evals, image generation) and deploys run only in GitHub Actions with repo secrets, never in local sandboxes.

| Part | Codex builds |
|---|---|
| 1. Foundations | BFL API notes, `config.py`, `storage.py`, `klein.py`, `drift.py`, tests, CI workflow |
| 2. Brains | `judge.py` (judge + bbox proposer), `agent.py` LangGraph loop, mocked tests |
| 3. Evals | eval harness, image-generation workflow (Klein T2I + a few CC0 photos), `evals.yml` manual Actions workflow, HTML image report, results table |
| 4. Interfaces | `api.py` FastAPI, `mcp_server.py`, web UI, Dockerfile |
| 5. Ship | App Runner deploy workflow, README, architecture diagram, final fixes from full-repo review |

Laptop needed only for: AWS IAM/OIDC setup (Part 5) and recording the demo GIF.

Part 1 review clarification: `klein_edit` returns the raw model output; bbox is
native guidance only. Local restriction is opt-in via `composite_region` in Part 2.

## Biggest risks
1. **Klein bbox / upload format.** Check BFL API docs first. Fallback: instruction-only edits; agent improves via prompt rewriting.
2. **Eval runtime and cost.** 50 images × 3 suites × up to 3 retries is hundreds of calls (~$0.009 per 1K edit on BFL). Run Suite A on 10 images first.
3. **Judge reliability.** Spot-check 20 judge verdicts by hand; report agreement rate in the README.

## Part 2 behavior clarifications

- MAX_RETRIES counts additional Klein generations (default 3, plus the initial
  generation). Repairs do not consume another generation; every generation can
  have at most one composite candidate. All candidates use the turn's source.
- Turn.final returns the last attempt when accepted, otherwise the best retained
  attempt by verdict score then least drift. Attempt order remains chronological.
  This updates the stub property's behavior without changing public function signatures.
- Anthropic's structured verdict includes explicit seam/location flags internally;
  public Verdict.reason encodes these as [seams] and [wrong_place] tags while
  keeping the original three-field Verdict interface. A seam-tagged attempt is
  never accepted. Location flags trigger a new region proposal on retry.
- Attempt.cost_usd is incremental spend allocated to that attempt: raw generations
  include Klein, the judge, and preceding proposer/rewrite calls; composites add
  only their own new judge cost. Summing attempts yields total turn spend without
  charging shared calls twice. Context-local accounting avoids cross-turn leakage.
- Token estimates use configurable input/output USD-per-million rates, default
  3/15. These are assumptions, not a verified quote for every JUDGE_MODEL; operators
  must configure the appropriate rates before paid runs. Logs include token counts
  and mark costs as configured estimates.

- Review MED 1: padded boxes covering at least 90% of image area are global
  (None). Retained boxed results without outside LPIPS use DINO for acceptance,
  retry feedback, and drift ranking.

- Review MED 3: rewrite_prompt gains backward-compatible previous_prompt=None.
  Every retry passes the original turn instruction as authoritative and supplies
  the last prompt only as context.

- Review LOW 4: Attempt gains repaired=False for backward compatibility. Only
  composite candidates are marked repaired=True, and session JSON preserves the
  flag so evals can distinguish local repair from native model preservation.

## Part 3 evaluation protocol

- The requested fixed synthetic dataset replaces the earlier CC0/Unsplash mix
  for this part. No images are generated during implementation or CI tests.
  `dataset.yml` is owner-dispatched, generates 50 seeded cases (20 portraits,
  15 products, 15 scenes), requests exact 1024x1024 1K images, stores JPEG q95,
  and proposes one reference box per image. Missing/global proposals stop the
  build rather than invent a reference region. Review the resulting dataset PR.
- Chains edit the same target object five times. The manifest's single fixed
  reference box is reused for every step and both modes. This is a fixed-region
  protocol, not automatic per-step ground-truth annotation. Dataset cases and
  boxes should be visually validated before interpreting experimental results.
- Suite A directly edits with the reference box and never composites. Suite B
  pairs baseline and guarded turns; Suite C runs separate five-turn sessions.
  Every retained attempt is scored against its own turn source using the SAME
  manifest reference box. Suite C also reports DINO against the original image.
  Guard acceptance remains the agent's own policy; the independently recomputed
  reference-box drift metrics are used for comparisons.
- Summary `baseline`, `raw`, and `guarded` groups summarize selected outputs.
  `guarded_without_repaired` excludes repaired selected outputs (an observational
  subset, NOT a hypothetical run without repairs). `guarded_all_attempts` and
  `guarded_unrepaired_attempts` describe all candidates with/without composites.
  Counts and null metrics are explicit. Candidate costs are incremental; selected
  output costs include all spend on that turn, including retries/failed repairs.
- Budget checks use ONLY newly appended cost-log records, before each paid
  request/SDK retry and between units. At or above the limit, or if cost is
  unknown, stop before the next paid call. The last accepted call can overshoot
  the ceiling; this is not a reservation or billing cap. Completed attempts and
  partial JSON/Markdown/HTML results are saved. An interrupted generation may be
  unjudged; Suite A marks its downloaded image as unscored. Unknown provider
  failure costs are never assumed to be zero. Failures save partial artifacts
  and exit nonzero; budget exhaustion exits cleanly.
- Workflow runs are serial; each runner should use its own cost log. This log-
  based guard is not a concurrent multi-process budget allocator. All rates are
  the existing configured estimates; real billing remains unverified offline.

## Cost redesign (2026-12-06)

Goal: a complete eval run for about $1-2 total and about $0.01 per production edit.

- JUDGE_MODEL defaults to `claude-haiku-5-5` (rates 0.10/0.50 per M tokens), low effort,
  images at max side 768 (`JUDGE_IMAGE_MAX_SIDE`). Calls use JSON-schema structured outputs
  (`output_config.format`) instead of forced tool_choice, which current Sonnet/Opus reject.
  Replies are still validated locally with the strict pydantic models; refusals fail closed.
- `driftless.cache`: content-addressed cache under `DATA_DIR/cache` for Anthropic calls and
  seeded Klein calls. Cache hits cost $0 and are not logged. The eval workflow persists it
  with actions/cache.
- The agent passes `seed=<attempt index>` to `klein_edit`, so every attempt is reproducible
  and cacheable, and retries still sample a new image.
- Drift metrics run before the judge. A guarded boxed attempt whose outside LPIPS exceeds
  LPIPS_MAX gets an `[unjudged]` verdict (score 1, not followed) and is repaired immediately;
  only the repair is judged. Repair no longer requires the raw verdict to be `followed`.
- `composite_region(..., feather=0)` gains an additive `feather` argument. The agent uses
  `feather_for(bbox)` (4% of the shorter side, minimum 2px). Blending happens inside the box
  only, so pixels outside it stay bit-identical.
- Unbilled failures log `cost_usd: 0.0` (Anthropic status/connection errors; BFL connect
  errors and 4xx submissions). Only genuinely unknown costs stop the budget guard.
- Evals: per-case failures are recorded and the run continues; dataset builder skips failed
  prompts and centre-crops to 1024. Defaults are 16 cases, Suite C on the first 6
  (`--chain-n`), $2 ceiling that includes dataset spend. One workflow builds the dataset
  (if none is committed), runs the evals and pushes results to the `eval-results` branch.
- Interfaces: `service.py` (shared), `api.py` (FastAPI + web UI at `/`), `mcp_server.py`
  (mcp 2.x `MCPServer`). Uploads are downscaled to `MAX_INPUT_SIDE` (1024). Paid edits are
  serialized and blocked once `DAILY_BUDGET_USD` of logged spend is reached today (UTC).
  `ACCESS_CODE`, when set, is required for POSTs.

"""LangGraph edit/evaluate/repair loop and JSON session persistence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import TypeAdapter

from driftless.budget import BudgetExceeded
from driftless.composite import composite_region, feather_for
from driftless.config import get_settings
from driftless.drift import DriftScore, drift_score
from driftless.judge import Verdict, capture_costs, judge, propose_bbox, rewrite_prompt
from driftless.klein import BBox, klein_edit
from driftless.storage import data_path, save_bytes


def _drift_rank(attempt: Attempt) -> float:
    if attempt.bbox is not None and attempt.drift.lpips_outside is not None:
        return -attempt.drift.lpips_outside
    return attempt.drift.dino_similarity - 1


@dataclass
class Attempt:
    output_path: str
    bbox: BBox | None
    prompt_used: str
    verdict: Verdict
    drift: DriftScore
    cost_usd: float
    repaired: bool = False


@dataclass
class Turn:
    instruction: str
    attempts: list[Attempt] = field(default_factory=list)
    accepted: bool = False

    @property
    def final(self) -> Attempt:
        if self.accepted:
            return self.attempts[-1]
        return max(self.attempts, key=lambda a: (a.verdict.score, _drift_rank(a)))


@dataclass
class Session:
    session_id: str
    original_path: str
    turns: list[Turn] = field(default_factory=list)

    @property
    def current_path(self) -> str:
        return self.turns[-1].final.output_path if self.turns else self.original_path


@dataclass
class _Context:
    source: str
    turn: Turn
    guard: bool
    prompt: str
    bbox: BBox | None = None
    edits: int = 0
    pending_cost: float = 0
    output: str = ""


class _State(TypedDict):
    ctx: _Context


def _acceptable(attempt: Attempt) -> bool:
    settings = get_settings()
    drift_ok = (
        attempt.drift.lpips_outside <= settings.lpips_max
        if attempt.bbox is not None and attempt.drift.lpips_outside is not None
        else attempt.drift.dino_similarity >= settings.dino_min
    )
    return (
        attempt.verdict.followed
        and attempt.verdict.score >= settings.min_score
        and "[seams]" not in attempt.verdict.reason
        and drift_ok
    )


def _propose(state: _State) -> _State:
    ctx = state["ctx"]
    if ctx.guard:
        with capture_costs() as costs:
            ctx.bbox = propose_bbox(ctx.source, ctx.prompt)
        ctx.pending_cost += sum(costs)
    return state


def _edit(state: _State) -> _State:
    ctx = state["ctx"]
    # A distinct deterministic seed per attempt makes runs reproducible and cacheable.
    result = klein_edit(ctx.source, ctx.prompt, ctx.bbox, seed=ctx.edits)
    ctx.output = result.output_path
    ctx.pending_cost += result.cost_usd
    ctx.edits += 1
    return state


def _needs_repair(ctx: _Context, metrics: DriftScore) -> bool:
    return (
        ctx.guard
        and ctx.bbox is not None
        and metrics.lpips_outside is not None
        and metrics.lpips_outside > get_settings().lpips_max
    )


def _evaluate(state: _State, *, repaired: bool = False) -> _State:
    ctx = state["ctx"]
    # Free local metrics run first. A raw guarded edit that drifted outside its box is going
    # to be repaired anyway, so it is not worth a paid judge call: only the repair is judged.
    metrics = drift_score(ctx.source, ctx.output, ctx.bbox)
    with capture_costs() as costs:
        if not repaired and _needs_repair(ctx, metrics):
            verdict = Verdict(
                False,
                1,
                f"[unjudged] outside-region LPIPS {metrics.lpips_outside:.3f} exceeds "
                "tolerance; repaired locally",
            )
        else:
            verdict = judge(ctx.source, ctx.output, ctx.turn.instruction)
    ctx.turn.attempts.append(
        Attempt(ctx.output, ctx.bbox, ctx.prompt, verdict, metrics, ctx.pending_cost + sum(costs))
    )
    ctx.pending_cost = 0
    return state


def _repair(state: _State) -> _State:
    ctx = state["ctx"]
    last = ctx.turn.attempts[-1]
    if _needs_repair(ctx, last.drift) and ctx.bbox is not None:
        ctx.output = composite_region(
            ctx.source, ctx.output, ctx.bbox, feather=feather_for(ctx.bbox)
        )
        _evaluate(state, repaired=True)
        ctx.turn.attempts[-1].repaired = True
    return state


def _decide(state: _State) -> _State:
    ctx = state["ctx"]
    ctx.turn.accepted = _acceptable(ctx.turn.attempts[-1])
    return state


def _route(state: _State) -> str:
    ctx = state["ctx"]
    return (
        END
        if (ctx.turn.accepted or not ctx.guard or ctx.edits >= 1 + get_settings().max_retries)
        else "retry"
    )


def _retry(state: _State) -> _State:
    ctx = state["ctx"]
    last = ctx.turn.attempts[-1]
    reason = last.verdict.reason
    if (
        last.bbox is not None
        and last.drift.lpips_outside is not None
        and last.drift.lpips_outside > get_settings().lpips_max
    ):
        reason += f"; outside-region LPIPS {last.drift.lpips_outside} exceeds tolerance"
    elif (
        last.bbox is None or last.drift.lpips_outside is None
    ) and last.drift.dino_similarity < get_settings().dino_min:
        reason += f"; global identity similarity {last.drift.dino_similarity} is too low"
    with capture_costs() as costs:
        ctx.prompt = rewrite_prompt(ctx.turn.instruction, reason, previous_prompt=ctx.prompt)
        if "[wrong_place]" in reason:
            ctx.bbox = propose_bbox(ctx.source, ctx.prompt)
    ctx.pending_cost += sum(costs)
    return state


def run_turn(session: Session, instruction: str, use_guard: bool = True) -> Turn:
    """Run an edit turn; baseline mode performs exactly one unboxed raw edit.

    MAX_RETRIES counts additional generations after the first. All retries start
    from the turn's source, so failed edits never accumulate into subsequent tries.
    """
    graph = StateGraph(_State)
    for name, node in [
        ("propose_bbox", _propose),
        ("edit", _edit),
        ("evaluate", _evaluate),
        ("repair", _repair),
        ("decide", _decide),
        ("retry", _retry),
    ]:
        graph.add_node(name, node)
    graph.add_edge(START, "propose_bbox")
    graph.add_edge("propose_bbox", "edit")
    graph.add_edge("edit", "evaluate")
    graph.add_edge("evaluate", "repair")
    graph.add_edge("repair", "decide")
    graph.add_conditional_edges("decide", _route, {END: END, "retry": "retry"})
    graph.add_edge("retry", "edit")
    turn = Turn(instruction)
    ctx = _Context(session.current_path, turn, use_guard, instruction)
    try:
        graph.compile().invoke(
            {"ctx": ctx}, {"recursion_limit": 8 * (get_settings().max_retries + 1) + 2}
        )
    except BudgetExceeded:
        if turn.attempts:
            session.turns.append(turn)
        raise
    session.turns.append(turn)
    return turn


def _session_name(session_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session_id):
        raise ValueError("Invalid session ID")
    return f"sessions/{session_id}.json"


def save_session(session: Session) -> None:
    """Write a session under DATA_DIR/sessions without dropping any attempts."""
    save_bytes(
        json.dumps(asdict(session), allow_nan=False).encode(), _session_name(session.session_id)
    )


def load_session(session_id: str) -> Session:
    return TypeAdapter(Session).validate_json(data_path(_session_name(session_id)).read_bytes())

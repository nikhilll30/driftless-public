"""Run raw-region, paired single-turn and paired five-turn evaluations."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from driftless.agent import Attempt, Session, Turn, run_turn
from driftless.budget import BudgetExceeded, paid_call_guard
from driftless.config import get_settings
from driftless.drift import drift_score
from driftless.judge import capture_costs, judge
from driftless.klein import klein_edit
from evals.manifest import Case, load_manifest


class Budget:
    def __init__(self, limit: float) -> None:
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("max-cost must be finite and nonnegative")
        self.limit = limit
        self.path = get_settings().cost_log_path
        self.offset = self.path.stat().st_size if self.path.exists() else 0

    def spend(self) -> tuple[float, int]:
        total, unknown = 0.0, 0
        if self.path.exists():
            with self.path.open() as log:
                log.seek(self.offset)
                for line in log:
                    record = json.loads(line)
                    cost = record.get("cost_usd")
                    if cost is None:
                        unknown += 1
                    elif not math.isfinite(float(cost)) or float(cost) < 0:
                        raise ValueError("Invalid logged cost")
                    else:
                        total += float(cost)
        return total, unknown

    def check(self) -> None:
        total, unknown = self.spend()
        if total >= self.limit or unknown:
            raise BudgetExceeded("Logged budget reached or cost unavailable")


def _mean(values: list[Any]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return statistics.mean(present) if present else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}
    modes = sorted({row["mode"] for row in rows})
    for mode in modes:
        candidates = [r for r in rows if r["mode"] == mode]
        subsets = {mode: [r for r in candidates if r["selected"]]}
        if mode == "guarded":
            subsets["guarded_without_repaired"] = [r for r in subsets[mode] if not r["repaired"]]
            subsets["guarded_all_attempts"] = candidates
            subsets["guarded_unrepaired_attempts"] = [r for r in candidates if not r["repaired"]]
        for name, selected in subsets.items():
            lpips = [
                r["drift"]["lpips_outside"]
                for r in selected
                if r["drift"]["lpips_outside"] is not None
            ]
            total_cost = (
                sum(r["turn_cost"] for r in selected)
                if "attempts" not in name
                else sum(r["cost_usd"] for r in selected)
            )
            groups[name] = {
                "n": len(selected),
                "followed_rate": _mean([r["verdict"]["followed"] for r in selected]),
                "mean_score": _mean([r["verdict"]["score"] for r in selected]),
                "mean_lpips_outside": _mean(lpips),
                "median_lpips_outside": statistics.median(lpips) if lpips else None,
                "pixel_identical_outside_rate": _mean(
                    [r["drift"]["pixel_identical_outside"] for r in selected]
                ),
                "mean_dino": _mean([r["drift"]["dino_similarity"] for r in selected]),
                "mean_original_dino": _mean([r["original_dino"] for r in selected]),
                "accept_rate": _mean([r["accepted"] for r in selected]),
                "repair_rate": _mean([r["repaired"] for r in selected]),
                "retries_per_turn": _mean([r["retries"] for r in selected]),
                "total_cost_usd": total_cost,
                "cost_per_edit_usd": total_cost / len(selected) if selected else None,
                "mean_latency_s": _mean([r["latency_s"] for r in selected]),
            }
    return groups


def _record(
    case: Case, suite: str, mode: str, step: int, source: str, turn: Turn, elapsed: float
) -> list[dict[str, Any]]:
    rows = []
    for index, attempt in enumerate(turn.attempts):
        reference_metrics = (
            attempt.drift
            if suite == "A"
            else drift_score(source, attempt.output_path, case.reference_bbox)
        )
        original_dino = (
            drift_score(case.path, attempt.output_path).dino_similarity if suite == "C" else None
        )
        rows.append(
            {
                "case_id": case.id,
                "suite": suite,
                "mode": mode,
                "step": step,
                "instruction": turn.instruction,
                "source": source,
                "original": case.path,
                "reference_bbox": case.reference_bbox,
                "attempt": index,
                "output": attempt.output_path,
                "repaired": attempt.repaired,
                "selected": attempt is turn.final,
                "accepted": turn.accepted,
                "verdict": asdict(attempt.verdict),
                "drift": asdict(reference_metrics),
                "original_dino": original_dino,
                "cost_usd": attempt.cost_usd,
                "turn_cost": sum(a.cost_usd for a in turn.attempts),
                "retries": max(0, sum(not a.repaired for a in turn.attempts) - 1),
                "latency_s": elapsed,
            }
        )
    return rows


def run_evals(
    suite: str = "A",
    n: int = 16,
    max_cost: float = 2,
    manifest: Path = Path("evals/manifest.jsonl"),
    output: Path = Path("evals/results"),
    chain_n: int = 6,
) -> dict[str, Any]:
    """Run suites under a hard logged-spend ceiling.

    Suite C (five-turn chains, two modes) is ~10x the calls of A/B per case, so it uses only the
    first `chain_n` cases. A failure in one case is recorded and the run moves on to the next.
    """
    if suite not in {"A", "B", "C", "all"} or n < 1:
        raise ValueError("Invalid suite or n")
    cases = load_manifest(manifest)[:n]
    if not cases:
        raise ValueError("Manifest is empty")
    budget = Budget(max_cost)
    results: dict[str, Any] = {}
    stopped = False
    output.mkdir(parents=True, exist_ok=True)
    with paid_call_guard(budget.check):
        for name in ["A", "B", "C"] if suite == "all" else [suite]:
            rows: list[dict[str, Any]] = []
            errors: list[dict[str, Any]] = []
            start_cost, _ = budget.spend()
            suite_cases = cases[: max(1, chain_n)] if name == "C" else cases
            for case in suite_cases:
                case_failed = False
                sessions = {
                    mode: Session(f"{name}-{case.id}-{mode}", case.path)
                    for mode in ("baseline", "guarded")
                }
                instructions = case.chain if name == "C" else [case.instruction]
                for step, instruction in enumerate(instructions):
                    for mode in ["raw"] if name == "A" else ["baseline", "guarded"]:
                        source = case.path if name == "A" else sessions[mode].current_path
                        started = time.monotonic()
                        recorded = False
                        pending_output: str | None = None
                        try:
                            budget.check()
                            if name == "A":
                                result = klein_edit(
                                    source, instruction, case.reference_bbox, seed=case.seed + step
                                )
                                pending_output = result.output_path
                                budget.check()
                                with capture_costs() as costs:
                                    verdict = judge(source, result.output_path, instruction)
                                metrics = drift_score(
                                    source, result.output_path, case.reference_bbox
                                )
                                settings = get_settings()
                                accepted = (
                                    verdict.followed
                                    and verdict.score >= settings.min_score
                                    and "[seams]" not in verdict.reason
                                    and (
                                        metrics.lpips_outside <= settings.lpips_max
                                        if metrics.lpips_outside is not None
                                        else metrics.dino_similarity >= settings.dino_min
                                    )
                                )
                                turn = Turn(
                                    instruction,
                                    [
                                        Attempt(
                                            result.output_path,
                                            case.reference_bbox,
                                            instruction,
                                            verdict,
                                            metrics,
                                            result.cost_usd + sum(costs),
                                        )
                                    ],
                                    accepted,
                                )
                            else:
                                turn = run_turn(
                                    sessions[mode], instruction, use_guard=mode == "guarded"
                                )
                            rows.extend(
                                _record(
                                    case, name, mode, step, source, turn, time.monotonic() - started
                                )
                            )
                            recorded = True
                            budget.check()
                        except BudgetExceeded:
                            if name != "A" and not recorded and len(sessions[mode].turns) > step:
                                rows.extend(
                                    _record(
                                        case,
                                        name,
                                        mode,
                                        step,
                                        source,
                                        sessions[mode].turns[-1],
                                        time.monotonic() - started,
                                    )
                                )
                            stopped = True
                            errors.append(
                                {
                                    "case_id": case.id,
                                    "step": step,
                                    "mode": mode,
                                    "reason": "budget_exceeded",
                                    "unscored_output": pending_output if not recorded else None,
                                }
                            )
                            break
                        except Exception as exc:
                            # Record provider/model/image failures and move on to the next
                            # case, so one moderation hit or timeout doesn't end the run.
                            case_failed = True
                            errors.append(
                                {
                                    "case_id": case.id,
                                    "step": step,
                                    "mode": mode,
                                    "reason": type(exc).__name__,
                                    "detail": str(exc)[:300],
                                }
                            )
                            break
                    if stopped or case_failed:
                        break
                if stopped:
                    break
            spent, unknown = budget.spend()
            results[name] = {
                "suite": name,
                "partial": stopped or bool(errors),
                "errors": errors,
                "rows": rows,
                "summary": aggregate(rows),
                "logged_cost_usd": spent - start_cost,
                "run_logged_cost_usd": spent,
                "unknown_cost_records": unknown,
            }
            (output / f"{name}.json").write_text(
                json.dumps(results[name], indent=2, allow_nan=False)
            )
            from evals.report import write_reports

            write_reports(results, output)
            if stopped:
                break
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["A", "B", "C", "all"], default="A")
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument("--chain-n", type=int, default=6)
    parser.add_argument("--max-cost", type=float, default=2)
    args = parser.parse_args()
    results = run_evals(args.suite, args.n, args.max_cost, chain_n=args.chain_n)
    failed = any(
        e["reason"] != "budget_exceeded" for result in results.values() for e in result["errors"]
    )
    if failed and not any(result["rows"] for result in results.values()):
        raise SystemExit("Evaluation failed with no results; partial artifacts saved")


if __name__ == "__main__":
    main()

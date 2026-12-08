import base64
import json
from collections import Counter
from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from driftless.agent import Attempt, Turn
from driftless.budget import BudgetExceeded, check_paid_call, paid_call_guard
from driftless.config import get_settings
from driftless.drift import DriftScore
from driftless.judge import Verdict
from evals import build_dataset, run
from evals.manifest import load_manifest
from evals.prompts import PROMPTS

BOX = (8, 8, 40, 40)
METRICS = DriftScore(0.9, 0.02, 0.95, False)


def log_cost(value):
    path = get_settings().cost_log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(json.dumps({"cost_usd": value}) + "\n")


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "source.jpg"
    Image.new("RGB", (64, 64), "blue").save(path)
    item = {
        "id": "case-1",
        "category": "portrait",
        "path": str(path),
        "prompt": "photo",
        "seed": 1,
        "instruction": "make jacket red",
        "reference_bbox": BOX,
        "chain": ["make jacket red"] * 5,
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(item) + "\n")
    return manifest


@pytest.fixture
def mock_turn(monkeypatch, manifest):
    source = load_manifest(manifest)[0].path

    def mocked(session, instruction, use_guard=True):
        check_paid_call()
        log_cost(0.1)
        turn = Turn(
            instruction,
            [
                Attempt(
                    source,
                    BOX if use_guard else None,
                    instruction,
                    Verdict(True, 8, "fine <script>bad()</script>"),
                    METRICS,
                    0.1,
                )
            ],
            True,
        )
        session.turns.append(turn)
        return turn

    turn = Mock(side_effect=mocked)
    score = Mock(return_value=METRICS)
    monkeypatch.setattr(run, "run_turn", turn)
    monkeypatch.setattr(run, "drift_score", score)
    return turn, score


def test_prompts_fixed_counts_and_seeds():
    assert len(PROMPTS) == 50
    assert Counter(p.category for p in PROMPTS) == {"portrait": 20, "product": 15, "scene": 15}
    assert len({p.seed for p in PROMPTS}) == len({p.id for p in PROMPTS}) == 50
    assert all(len(p.chain) == 5 and p.instruction == p.chain[0] for p in PROMPTS)


def test_manifest_validation(manifest):
    case = load_manifest(manifest)[0]
    assert case.reference_bbox == BOX
    manifest.write_text(manifest.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(manifest)


def test_manifest_bad_box(manifest):
    item = json.loads(manifest.read_text())
    item["reference_bbox"] = [0, 0, 1000, 1000]
    manifest.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="bbox"):
        load_manifest(manifest)


def test_same_reference_for_both_modes_and_embedded_report(manifest, mock_turn, tmp_path):
    turns, scores = mock_turn
    result = run.run_evals("B", 1, 5, manifest, tmp_path / "results")["B"]
    assert [c.kwargs["use_guard"] for c in turns.call_args_list] == [False, True]
    assert [c.args[2] for c in scores.call_args_list] == [BOX, BOX]
    assert not result["partial"] and len(result["rows"]) == 2
    report = (tmp_path / "results/report.html").read_text()
    assert 'name="viewport"' in report and "data:image/jpeg;base64," in report
    assert "https://" not in report and "http://" not in report
    assert "<script>" not in report and "&lt;script&gt;" in report
    import re

    for encoded in re.findall(r'data:image/jpeg;base64,([^" ]+)', report):
        image = Image.open(BytesIO(base64.b64decode(encoded)))
        assert max(image.size) <= 512


def test_chain_scores_original_and_each_source(manifest, mock_turn, tmp_path):
    turns, scores = mock_turn
    result = run.run_evals("C", 1, 5, manifest, tmp_path / "results")["C"]
    assert turns.call_count == 10 and len(result["rows"]) == 10
    reference_calls = [c for c in scores.call_args_list if len(c.args) == 3]
    original_calls = [c for c in scores.call_args_list if len(c.args) == 2]
    assert len(reference_calls) == len(original_calls) == 10
    assert all(c.args[2] == BOX for c in reference_calls)
    assert all(c.args[0] == load_manifest(manifest)[0].path for c in original_calls)


def test_budget_stops_and_saves_partial(manifest, mock_turn, tmp_path):
    log_cost(100)  # Exclude historical costs from this run.
    turns, _ = mock_turn
    results = run.run_evals("B", 1, 0.05, manifest, tmp_path / "results")
    partial = results["B"]
    assert partial["partial"] and turns.call_count == 1
    assert partial["logged_cost_usd"] == pytest.approx(0.1)
    assert len(partial["rows"]) == 1
    assert json.loads((tmp_path / "results/B.json").read_text())["partial"]
    assert (tmp_path / "results/report.html").exists()


def test_zero_budget_calls_nothing(manifest, mock_turn, tmp_path):
    turns, _ = mock_turn
    result = run.run_evals("all", 1, 0, manifest, tmp_path / "results")
    turns.assert_not_called()
    assert result["A"]["partial"] and result["A"]["rows"] == []


def test_unknown_cost_stops_budget():
    budget = run.Budget(10)
    log_cost(None)
    with pytest.raises(BudgetExceeded):
        budget.check()


def test_guard_context_resets():
    def stop():
        raise BudgetExceeded()

    with paid_call_guard(stop), pytest.raises(BudgetExceeded):
        check_paid_call()
    check_paid_call()


def test_aggregation_repaired_split(manifest, mock_turn, tmp_path):
    result = run.run_evals("B", 1, 5, manifest, tmp_path / "results")["B"]
    raw = result["rows"][1]
    composite = raw | {
        "repaired": True,
        "cost_usd": 0.02,
        "drift": {**raw["drift"], "lpips_outside": 0.0},
    }
    raw["selected"] = False
    summary = run.aggregate([result["rows"][0], raw, composite])
    assert summary["guarded"]["repair_rate"] == 1
    assert summary["guarded_without_repaired"]["n"] == 0
    assert summary["guarded_all_attempts"]["mean_lpips_outside"] == pytest.approx(0.01)
    assert summary["guarded_unrepaired_attempts"]["mean_lpips_outside"] == pytest.approx(0.02)
    assert summary["guarded_all_attempts"]["total_cost_usd"] == pytest.approx(0.12)


def test_dataset_builder_mocked(monkeypatch, tmp_path):
    source = tmp_path / "generated.png"
    Image.new("RGB", (1024, 1024), "blue").save(source)
    generate = Mock(return_value=Mock(output_path=str(source)))
    propose = Mock(return_value=BOX)
    monkeypatch.setattr(build_dataset, "klein_generate", generate)
    monkeypatch.setattr(build_dataset, "propose_bbox", propose)
    build_dataset.build_dataset(2, tmp_path / "evals")
    cases = load_manifest(tmp_path / "evals/manifest.jsonl")
    assert len(cases) == generate.call_count == propose.call_count == 2
    assert Image.open(cases[0].path).size == (1024, 1024)
    assert Image.open(cases[0].path).format == "JPEG"
    assert generate.call_args_list[0].kwargs == {"resolution": "1K", "seed": PROMPTS[0].seed}


def test_raw_suite_calls_native_box_without_agent(manifest, monkeypatch, tmp_path):
    from driftless.klein import EditResult

    case = load_manifest(manifest)[0]
    edit = Mock(return_value=EditResult(case.path, "task", 0.01, 1))
    evaluate = Mock(return_value=Verdict(True, 9, "fine"))
    forbidden_agent = Mock(side_effect=AssertionError("Suite A cannot use an agent"))
    monkeypatch.setattr(run, "klein_edit", edit)
    monkeypatch.setattr(run, "judge", evaluate)
    monkeypatch.setattr(run, "drift_score", Mock(return_value=METRICS))
    monkeypatch.setattr(run, "run_turn", forbidden_agent)
    rows = run.run_evals("A", 1, 5, manifest, tmp_path / "results")["A"]["rows"]
    edit.assert_called_once_with(case.path, case.instruction, BOX, seed=case.seed)
    assert rows[0]["mode"] == "raw" and not rows[0]["repaired"]


def test_budget_stops_inside_real_graph_and_retains_attempt(manifest, monkeypatch, tmp_path):
    from driftless import agent
    from driftless.klein import EditResult

    case = load_manifest(manifest)[0]
    monkeypatch.setattr(agent, "propose_bbox", Mock(return_value=BOX))
    monkeypatch.setattr(
        agent, "klein_edit", Mock(return_value=EditResult(case.path, "task", 0.01, 1))
    )

    def paid_judge(*args):
        check_paid_call()
        log_cost(0.2)
        return Verdict(False, 2, "incorrect")

    monkeypatch.setattr(agent, "judge", paid_judge)
    monkeypatch.setattr(agent, "drift_score", Mock(return_value=METRICS))

    def blocked_rewrite(*args, **kwargs):
        check_paid_call()
        raise AssertionError("A rewrite must not pass the budget check")

    monkeypatch.setattr(agent, "rewrite_prompt", blocked_rewrite)
    monkeypatch.setattr(run, "drift_score", Mock(return_value=METRICS))
    # Baseline logs .2 and stops after one edit; directly use guarded execution
    # to verify interruption before a retry keeps its evaluated candidate.
    budget = run.Budget(0.1)
    session = agent.Session("partial", case.path)
    with paid_call_guard(budget.check), pytest.raises(BudgetExceeded):
        agent.run_turn(session, "red")
    assert len(session.turns[0].attempts) == 1
    assert not session.turns[0].accepted


def test_paid_sdk_and_bfl_posts_are_guarded(manifest, monkeypatch, respx_mock):
    from unittest.mock import MagicMock

    from driftless import judge as judge_module
    from driftless.klein import ENDPOINT, klein_generate

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    factory = MagicMock()
    monkeypatch.setattr(judge_module, "Anthropic", factory)
    route = respx_mock.post(ENDPOINT).respond(200)

    def stop():
        raise BudgetExceeded()

    with paid_call_guard(stop):
        with pytest.raises(BudgetExceeded):
            judge_module.judge(
                load_manifest(manifest)[0].path, load_manifest(manifest)[0].path, "red"
            )
        with pytest.raises(BudgetExceeded):
            klein_generate("fox")
    factory.return_value.__enter__.return_value.messages.create.assert_not_called()
    assert route.call_count == 0


def test_provider_error_keeps_partial_artifacts(manifest, mock_turn, tmp_path):
    turns, _ = mock_turn
    good = turns.side_effect
    count = [0]

    def fail_second(*args, **kwargs):
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError("provider failed")
        return good(*args, **kwargs)

    turns.side_effect = fail_second
    result = run.run_evals("B", 1, 5, manifest, tmp_path / "results")["B"]
    assert result["partial"] and len(result["rows"]) == 1
    assert result["errors"][0]["reason"] == "RuntimeError"


def test_unscored_raw_output_survives_budget_stop(manifest, monkeypatch, tmp_path):
    from driftless.klein import EditResult

    case = load_manifest(manifest)[0]

    def edit(*args, **kwargs):
        log_cost(0.2)
        return EditResult(case.path, "task", 0.2, 1)

    evaluate = Mock(side_effect=AssertionError("Judge must not run over budget"))
    monkeypatch.setattr(run, "klein_edit", edit)
    monkeypatch.setattr(run, "judge", evaluate)
    result = run.run_evals("A", 1, 0.1, manifest, tmp_path / "results")["A"]
    assert result["partial"] and not result["rows"]
    assert result["errors"][0]["unscored_output"] == case.path
    assert "unscored output" in (tmp_path / "results/report.html").read_text()
    evaluate.assert_not_called()


def test_report_marks_repaired_attempts_and_groups_chain_cases(manifest, mock_turn, tmp_path):
    from evals.report import write_reports

    result = run.run_evals("C", 1, 5, manifest, tmp_path / "results")
    result["C"]["rows"][1]["repaired"] = True
    write_reports(result, tmp_path / "results")
    report = (tmp_path / "results/report.html").read_text()
    assert report.count("<article>") == 1
    assert "Repaired locally" in report and "Original DINO" in report
    assert "http://" not in report and "https://" not in report


def test_dataset_builder_skips_failures_and_fixes_size(monkeypatch, tmp_path):
    wide = tmp_path / "wide.png"
    Image.new("RGB", (1200, 900), "blue").save(wide)
    calls = [0]

    def generate(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("moderated")
        return Mock(output_path=str(wide), cost_usd=0.009)

    propose = Mock(side_effect=[BOX, None])
    monkeypatch.setattr(build_dataset, "klein_generate", generate)
    monkeypatch.setattr(build_dataset, "propose_bbox", propose)
    summary = build_dataset.build_dataset(3, tmp_path / "evals")
    cases = load_manifest(tmp_path / "evals/manifest.jsonl")
    assert summary["built"] == len(cases) == 1 and len(summary["skipped"]) == 2
    assert Image.open(cases[0].path).size == (1024, 1024)


def test_one_failed_case_does_not_end_the_run(manifest, mock_turn, tmp_path):
    turns, _ = mock_turn
    good = turns.side_effect
    second = manifest.parent / "manifest2.jsonl"
    row = json.loads(manifest.read_text())
    second.write_text(
        json.dumps(row | {"id": "bad"}) + "\n" + json.dumps(row | {"id": "good"}) + "\n"
    )

    def fail_first_case(session, *args, **kwargs):
        if session.session_id.startswith("B-bad"):
            raise RuntimeError("moderated")
        return good(session, *args, **kwargs)

    turns.side_effect = fail_first_case
    result = run.run_evals("B", 2, 5, second, tmp_path / "results")["B"]
    assert {r["case_id"] for r in result["rows"]} == {"good"}
    assert result["errors"][0]["case_id"] == "bad"


def test_chain_suite_uses_chain_n(manifest, mock_turn, tmp_path):
    second = manifest.parent / "manifest3.jsonl"
    row = json.loads(manifest.read_text())
    second.write_text("".join(json.dumps(row | {"id": f"c{i}"}) + "\n" for i in range(3)))
    result = run.run_evals("C", 3, 50, second, tmp_path / "results", chain_n=2)["C"]
    assert {r["case_id"] for r in result["rows"]} == {"c0", "c1"}

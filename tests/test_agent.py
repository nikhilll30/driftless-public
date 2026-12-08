from unittest.mock import Mock

import pytest

from driftless import agent
from driftless.config import get_settings
from driftless.drift import DriftScore
from driftless.judge import Verdict
from driftless.klein import EditResult

BOX = (8, 8, 40, 40)
GOOD = Verdict(True, 9, "correct")
BAD = Verdict(False, 3, "wrong color")
METRICS = DriftScore(0.95, 0.01, 0.99, False)


@pytest.fixture
def deps(monkeypatch):
    propose = Mock(return_value=BOX)
    edit = Mock(
        side_effect=lambda *args, **kwargs: EditResult(f"out{edit.call_count}.png", "id", 0.009, 1)
    )
    judge = Mock(return_value=GOOD)
    drift = Mock(return_value=METRICS)
    rewrite = Mock(return_value="fixed prompt")
    composite = Mock(return_value="composite.png")
    for name, value in [
        ("propose_bbox", propose),
        ("klein_edit", edit),
        ("judge", judge),
        ("drift_score", drift),
        ("rewrite_prompt", rewrite),
        ("composite_region", composite),
    ]:
        monkeypatch.setattr(agent, name, value)
    return propose, edit, judge, drift, rewrite, composite


def test_first_accept(deps):
    _, edit, _, _, rewrite, _ = deps
    session = agent.Session("test", "source.png")
    turn = agent.run_turn(session, "red jacket")
    assert turn.accepted and len(turn.attempts) == 1
    assert session.current_path == "out1.png"
    edit.assert_called_once_with("source.png", "red jacket", BOX, seed=0)
    rewrite.assert_not_called()


def test_retry_accept_reproposes_wrong_place(deps):
    propose, edit, judge, _, rewrite, _ = deps
    judge.side_effect = [Verdict(False, 2, "[wrong_place] on the right"), GOOD]
    turn = agent.run_turn(agent.Session("s", "source.png"), "red jacket")
    assert turn.accepted and edit.call_count == 2 and propose.call_count == 2
    rewrite.assert_called_once_with(
        "red jacket", "[wrong_place] on the right", previous_prompt="red jacket"
    )
    assert all(call.args[0] == "source.png" for call in edit.call_args_list)


def test_exhausted_best_and_tiebreak(deps, monkeypatch):
    _, edit, judge, drift, _, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "2")
    judge.side_effect = [Verdict(False, 8, "first"), Verdict(False, 8, "second"), BAD]
    drift.side_effect = [DriftScore(0.9, 0.03, 0.9, False), METRICS, METRICS]
    session = agent.Session("s", "source.png")
    turn = agent.run_turn(session, "red")
    assert not turn.accepted and edit.call_count == 3
    assert len(turn.attempts) == 3 and turn.final.output_path == "out2.png"
    assert session.current_path == "out2.png"


def test_repair_path(deps):
    _, edit, judge, drift, _, composite = deps
    drift.side_effect = [DriftScore(0.9, 0.2, 0.8, False), DriftScore(0.9, 0, 1, True)]
    turn = agent.run_turn(agent.Session("s", "source.png"), "red")
    assert turn.accepted and len(turn.attempts) == 2
    assert turn.final.output_path == "composite.png"
    assert [attempt.repaired for attempt in turn.attempts] == [False, True]
    composite.assert_called_once_with("source.png", "out1.png", BOX, feather=2)
    # The drifted raw edit is not judged (saves a paid call); only the repair is.
    assert judge.call_count == 1 and edit.call_count == 1
    assert "[unjudged]" in turn.attempts[0].verdict.reason


def test_composite_seams_not_accepted(deps, monkeypatch):
    _, _, judge, drift, _, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "0")
    judge.side_effect = [Verdict(True, 9, "[seams] visible border")]
    drift.side_effect = [DriftScore(0.9, 0.2, 0.8, False), DriftScore(0.9, 0, 1, True)]
    assert not agent.run_turn(agent.Session("s", "source.png"), "red").accepted


def test_baseline(deps):
    propose, edit, judge, _, rewrite, composite = deps
    judge.return_value = BAD
    turn = agent.run_turn(agent.Session("s", "source.png"), "red", use_guard=False)
    assert not turn.accepted and len(turn.attempts) == 1
    edit.assert_called_once_with("source.png", "red", None, seed=0)
    propose.assert_not_called()
    rewrite.assert_not_called()
    composite.assert_not_called()


@pytest.mark.parametrize("dino,accepted", [(0.86, True), (0.84, False)])
def test_global_uses_dino(deps, monkeypatch, dino, accepted):
    propose, _, _, drift, _, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "0")
    propose.return_value = None
    drift.return_value = DriftScore(dino, None, None, None)
    assert agent.run_turn(agent.Session("s", "source.png"), "night").accepted is accepted


def test_session_roundtrip(deps):
    session = agent.Session("my-session", "source.png")
    agent.run_turn(session, "red")
    agent.save_session(session)
    restored = agent.load_session("my-session")
    assert restored == session
    assert restored.current_path == session.current_path
    assert restored.turns[0].attempts[0].bbox == BOX
    with pytest.raises(ValueError):
        agent.load_session("../outside")


def test_cost_accounting(deps, monkeypatch):
    def charged_propose(*args):
        from driftless.judge import _costs

        _costs.get().append(0.002)
        return BOX

    def charged_judge(*args):
        from driftless.judge import _costs

        _costs.get().append(0.003)
        return GOOD

    monkeypatch.setattr(agent, "propose_bbox", charged_propose)
    monkeypatch.setattr(agent, "judge", charged_judge)
    turn = agent.run_turn(agent.Session("s", "source.png"), "red")
    assert turn.final.cost_usd == pytest.approx(0.009 + 0.002 + 0.003)
    assert get_settings().max_retries == 3


def test_retry_and_repair_costs_are_not_double_counted(deps, monkeypatch):
    _, _, _, drift, _, _ = deps
    from driftless.judge import _costs

    def charged_propose(*args):
        _costs.get().append(0.002)
        return BOX

    results = iter([BAD, GOOD, GOOD])

    def charged_judge(*args):
        _costs.get().append(0.003)
        return next(results)

    def charged_rewrite(*args, **kwargs):
        _costs.get().append(0.001)
        return "rewritten"

    monkeypatch.setattr(agent, "propose_bbox", charged_propose)
    monkeypatch.setattr(agent, "judge", charged_judge)
    monkeypatch.setattr(agent, "rewrite_prompt", charged_rewrite)
    drift.side_effect = [METRICS, DriftScore(0.9, 0.2, 0.8, False), METRICS]
    session = agent.Session("s", "source.png")
    turn = agent.run_turn(session, "red")
    assert turn.accepted and len(turn.attempts) == 3
    # Two edits, one proposal, two judges (the drifted raw edit is skipped), one rewrite.
    assert sum(a.cost_usd for a in turn.attempts) == pytest.approx(0.018 + 0.002 + 0.006 + 0.001)
    agent.save_session(session)
    assert agent.load_session("s") == session


def test_low_quality_cannot_accept_even_with_low_drift(deps, monkeypatch):
    _, _, judge, _, _, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "0")
    judge.return_value = Verdict(True, 6, "rough texture")
    assert not agent.run_turn(agent.Session("s", "source.png"), "red").accepted


@pytest.mark.parametrize("dino,accepted", [(0.86, True), (0.84, False)])
def test_full_box_uses_dino(deps, monkeypatch, dino, accepted):
    propose, edit, _, drift, _, composite = deps
    monkeypatch.setenv("MAX_RETRIES", "0")
    propose.return_value = (0, 0, 64, 64)
    drift.return_value = DriftScore(dino, None, None, True)
    turn = agent.run_turn(agent.Session("s", "source.png"), "red")
    assert turn.accepted is accepted
    assert edit.call_count == 1
    composite.assert_not_called()


def test_full_box_retry_uses_dino_feedback(deps, monkeypatch):
    propose, _, _, drift, rewrite, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "1")
    propose.return_value = (0, 0, 64, 64)
    drift.side_effect = [DriftScore(0.8, None, None, True), DriftScore(0.9, None, None, True)]
    assert agent.run_turn(agent.Session("s", "source.png"), "red").accepted
    reason = rewrite.call_args.args[1]
    assert "global identity" in reason and "LPIPS" not in reason


def test_every_rewrite_uses_original_instruction(deps, monkeypatch):
    _, _, judge, _, rewrite, _ = deps
    monkeypatch.setenv("MAX_RETRIES", "2")
    judge.side_effect = [BAD, BAD, GOOD]
    rewrite.side_effect = ["first rewrite", "second rewrite"]
    assert agent.run_turn(agent.Session("s", "source.png"), "original request").accepted
    assert [c.args[0] for c in rewrite.call_args_list] == ["original request"] * 2
    assert [c.kwargs["previous_prompt"] for c in rewrite.call_args_list] == [
        "original request",
        "first rewrite",
    ]


def test_repair_flag_persists_and_old_sessions_default_false(deps):
    import json

    from driftless.storage import data_path

    _, _, _, drift, _, _ = deps
    drift.side_effect = [DriftScore(0.9, 0.2, 0.8, False), METRICS]
    session = agent.Session("repairs", "source.png")
    agent.run_turn(session, "red")
    agent.save_session(session)
    assert [a.repaired for a in agent.load_session("repairs").turns[0].attempts] == [False, True]
    path = data_path("sessions/repairs.json")
    payload = json.loads(path.read_text())
    assert payload["turns"][0]["attempts"][1]["repaired"] is True
    for attempt in payload["turns"][0]["attempts"]:
        del attempt["repaired"]
    path.write_text(json.dumps(payload))
    assert not any(a.repaired for a in agent.load_session("repairs").turns[0].attempts)


def test_retry_seeds_differ_per_attempt(deps):
    _, edit, judge, _, _, _ = deps
    judge.side_effect = [BAD, GOOD]
    agent.run_turn(agent.Session("s", "source.png"), "red")
    assert [c.kwargs["seed"] for c in edit.call_args_list] == [0, 1]

import base64
import json
from datetime import UTC, datetime
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from driftless import api, mcp_server, service
from driftless.agent import Attempt, Turn
from driftless.budget import check_paid_call
from driftless.config import get_settings
from driftless.drift import DriftScore
from driftless.judge import Verdict
from driftless.storage import save_bytes


def png_b64(size=(2048, 1024)):
    out = BytesIO()
    Image.new("RGB", size, "blue").save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


@pytest.fixture
def fake_turn(monkeypatch):
    calls = []

    def run_turn(session, instruction, use_guard=True):
        check_paid_call()
        calls.append((instruction, use_guard))
        out = BytesIO()
        Image.new("RGB", (64, 64), "red").save(out, format="PNG")
        path = str(save_bytes(out.getvalue()))
        attempt = Attempt(
            path, (1, 1, 9, 9), instruction, Verdict(True, 9, "ok"),
            DriftScore(0.97, 0.0, 1.0, True), 0.01, repaired=True,
        )
        turn = Turn(instruction, [attempt], True)
        session.turns.append(turn)
        log = get_settings().cost_log_path
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), "cost_usd": 0.01}) + "\n")
        return turn

    monkeypatch.setattr(service, "run_turn", run_turn)
    return calls


@pytest.fixture
def client():
    return TestClient(api.app)


def test_full_flow(client, fake_turn):
    assert "Driftless" in client.get("/").text
    created = client.post("/sessions", json={"image": "data:image/png;base64," + png_b64()})
    assert created.status_code == 200
    session = created.json()
    # Uploads are downscaled so Klein stays in its cheapest tier.
    original = client.get(session["original_url"])
    assert Image.open(BytesIO(original.content)).size == (1024, 512)
    edited = client.post(f"/sessions/{session['session_id']}/edit", json={"instruction": "red"})
    assert edited.status_code == 200
    turn = edited.json()["turns"][0]
    assert turn["summary"]["accepted"] and turn["summary"]["repaired"]
    assert turn["source_url"] == session["original_url"]
    assert client.get(turn["final_url"]).status_code == 200
    assert client.get(f"/sessions/{session['session_id']}").json()["total_cost_usd"] == 0.01
    assert fake_turn == [("red", True)]
    assert client.get("/healthz").json()["spent_today_usd"] == 0.01


def test_daily_budget_blocks_edits(client, fake_turn, monkeypatch):
    monkeypatch.setenv("DAILY_BUDGET_USD", "0.01")
    get_settings.cache_clear()
    sid = client.post("/sessions", json={"image": png_b64()}).json()["session_id"]
    assert client.post(f"/sessions/{sid}/edit", json={"instruction": "a"}).status_code == 200
    assert client.post(f"/sessions/{sid}/edit", json={"instruction": "b"}).status_code == 429
    assert len(fake_turn) == 1


def test_access_code(client, fake_turn, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "secret")
    get_settings.cache_clear()
    assert client.post("/sessions", json={"image": png_b64()}).status_code == 401
    ok = client.post("/sessions", json={"image": png_b64()}, headers={"X-Access-Code": "secret"})
    assert ok.status_code == 200
    assert client.get("/healthz").json()["access_code_required"]


@pytest.mark.parametrize("image", ["not base64!", base64.b64encode(b"hello").decode()])
def test_bad_images(client, image):
    assert client.post("/sessions", json={"image": image}).status_code == 400


def test_unknown_session_and_file_traversal(client):
    assert client.get("/sessions/nope").status_code == 404
    assert client.get("/sessions/..%2Fx").status_code == 404
    assert client.get("/files/sessions/x.json").status_code == 404
    assert client.get("/files/images/../../etc/passwd").status_code == 404


def test_mcp_tools(tmp_path, fake_turn):
    path = tmp_path / "in.png"
    Image.new("RGB", (100, 80), "green").save(path)
    started = mcp_server.start_session(image_path=str(path))
    result = mcp_server.edit_image(started["session_id"], "make it red")
    assert result["turns"][0]["accepted"] and result["turns"][0]["lpips_outside"] == 0.0
    history = mcp_server.get_session_history(started["session_id"])
    assert history["turns"][0]["instruction"] == "make it red"
    with pytest.raises(ValueError):
        mcp_server.start_session()


def test_file_route_checks_resolved_path(client):
    from driftless.storage import save_bytes as save

    save(b"{}", "sessions/abc.json")
    assert client.get("/files/images/../sessions/abc.json").status_code == 404
    assert client.get("/files/uploads/%2E%2E/sessions/abc.json").status_code == 404


def test_edit_reloads_session_under_lock(client, fake_turn, monkeypatch):
    sid = client.post("/sessions", json={"image": png_b64()}).json()["session_id"]
    loads = []
    original = service.get_session

    def tracking(session_id):
        loads.append(service._edit_lock.locked())
        return original(session_id)

    monkeypatch.setattr(service, "get_session", tracking)
    service.edit(sid, "red")
    assert loads[-1] is True


def test_access_code_guards_history_and_images(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "secret")
    get_settings.cache_clear()
    good = {"X-Access-Code": "secret"}
    with TestClient(api.app, base_url="https://testserver") as browser:
        started = browser.post("/sessions", json={"image": png_b64()}, headers=good)
        assert started.status_code == 200
        sid, original = started.json()["session_id"], started.json()["original_url"]
        assert len(sid) >= 22  # 128 random bits, not guessable
        assert "driftless_access" in started.cookies
        assert "secret" not in started.headers["set-cookie"]
        # The cookie set above covers the browser's own reads, including <img> requests.
        assert browser.get(f"/sessions/{sid}").status_code == 200
        image = browser.get(original)
        assert image.status_code == 200
        assert image.headers["cache-control"].startswith("private")
    with TestClient(api.app, base_url="https://testserver") as stranger:
        assert stranger.get(f"/sessions/{sid}").status_code == 401
        assert stranger.get(original).status_code == 401
        assert stranger.post(f"/sessions/{sid}/edit", json={"instruction": "x"}).status_code == 401
        stranger.cookies.set("driftless_access", "guess")
        assert stranger.get(original).status_code == 401
        assert stranger.get(f"/sessions/{sid}", headers=good).status_code == 200


def test_web_ui_sends_access_code_on_every_request():
    page = TestClient(api.app).get("/").text
    # GET /sessions/{id} on reload must carry X-Access-Code, not only the POSTs.
    assert ': { headers });' in page

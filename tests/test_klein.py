import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from driftless import klein

POLL = "https://api.eu.bfl.ai/v1/get_result?id=task"
ASSET = "https://cdn.example.com/output.png"


def png(color=180, size=(64, 64)):
    output = BytesIO()
    Image.new("RGB", size, (color,) * 3).save(output, format="PNG")
    return output.getvalue()


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(klein.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(klein.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    return now


def setup_api(respx_mock, statuses=None, cost=0.9):
    post = respx_mock.post(klein.ENDPOINT).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "task",
                "polling_url": POLL,
                "cost": cost,
            },
        )
    )
    responses = [
        httpx.Response(200, json={"status": state, "result": {"sample": ASSET}})
        for state in (statuses or ["Ready"])
    ]
    poll = respx_mock.get(POLL).mock(side_effect=responses)
    asset = respx_mock.get(ASSET).respond(200, content=png())
    return post, poll, asset


def test_generate_success(respx_mock):
    post, _, asset = setup_api(respx_mock)
    result = klein.klein_generate("a fox", seed=7)
    assert result.request_id == "task"
    assert result.cost_usd == pytest.approx(0.009)
    assert Image.open(result.output_path).size == (64, 64)
    assert json.loads(post.calls[0].request.content) == {
        "prompt": "a fox",
        "seed": 7,
        "width": 1024,
        "height": 1024,
        "output_format": "png",
    }
    assert post.calls[0].request.headers["x-key"] == "test-key"
    assert post.calls[0].request.extensions["timeout"]["read"] == 60
    assert "x-key" not in asset.calls[0].request.headers
    log = json.loads(Path("logs/costs.jsonl").read_text())
    assert log["cost_usd"] == pytest.approx(0.009)
    assert log["status"] == "saved"
    assert log["model"] == "flux-3-image-klein"


def test_edit_boxes_and_raw_output(respx_mock, tmp_path):
    post, _, _ = setup_api(respx_mock)
    source = tmp_path / "before.png"
    source.write_bytes(png(50, (80, 80)))
    result = klein.klein_edit(str(source), "red jacket", bbox=(8, 8, 40, 40))
    payload = json.loads(post.calls[0].request.content)
    assert Image.open(BytesIO(base64.b64decode(payload["images"][0]))).size == (80, 80)
    rows = json.loads(payload["prompt"].split("unchanged. ", 1)[1])
    assert rows[0]["tgt_bbox"] == [100, 100, 500, 500]
    assert rows[0]["from"] is None
    assert payload["width"] == 80 and payload["height"] == 80
    assert "resolution" not in payload and "aspect_ratio" not in payload
    assert Path(result.output_path).read_bytes() == png()


def test_pending_polling(respx_mock):
    _, poll, _ = setup_api(respx_mock, ["Pending", "Processing", "Ready"])
    result = klein.klein_generate("fox")
    assert poll.call_count == 3
    assert result.latency_s == 6


@pytest.mark.parametrize("code", [429])
def test_retry_submission(respx_mock, code):
    post, _, _ = setup_api(respx_mock)
    post.mock(
        side_effect=[
            httpx.Response(code),
            httpx.Response(
                200,
                json={
                    "id": "task",
                    "polling_url": POLL,
                    "cost": 0.9,
                },
            ),
        ]
    )
    klein.klein_generate("fox")
    assert post.call_count == 2
    assert len(Path("logs/costs.jsonl").read_text().splitlines()) == 1


def test_retry_exhausted(respx_mock):
    post = respx_mock.post(klein.ENDPOINT).respond(429)
    with pytest.raises(httpx.HTTPStatusError):
        klein.klein_generate("fox")
    assert post.call_count == 3
    record = json.loads(Path("logs/costs.jsonl").read_text())
    assert record["cost_usd"] == 0.0 and record["cost_source"] == "not_submitted"


@pytest.mark.parametrize("code", [400, 402, 403, 422, 500, 503])
def test_no_retry_client_error(respx_mock, code):
    post = respx_mock.post(klein.ENDPOINT).respond(code)
    with pytest.raises(httpx.HTTPStatusError):
        klein.klein_generate("fox")
    assert post.call_count == 1


def test_poll_deadline(respx_mock):
    setup_api(respx_mock)
    poll = respx_mock.get(POLL).respond(200, json={"status": "Pending"})
    with pytest.raises(TimeoutError, match="180"):
        klein.klein_generate("fox")
    assert poll.call_count <= 90
    assert json.loads(Path("logs/costs.jsonl").read_text())["cost_usd"] == pytest.approx(0.009)


def test_transport_timeout_no_resubmission(respx_mock):
    post = respx_mock.post(klein.ENDPOINT).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(httpx.ReadTimeout):
        klein.klein_generate("fox")
    assert post.call_count == 1


def test_poll_retry_does_not_resubmit(respx_mock):
    post, poll, _ = setup_api(respx_mock)
    poll.mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(
                200,
                json={
                    "status": "Ready",
                    "result": {"sample": ASSET},
                },
            ),
        ]
    )
    klein.klein_generate("fox")
    assert poll.call_count == 2
    assert post.call_count == 1


@pytest.mark.parametrize(
    "status", ["Request Moderated", "Content Moderated", "Error", "Task not found", "Failed"]
)
def test_terminal_status(respx_mock, status):
    setup_api(respx_mock, [status])
    with pytest.raises(RuntimeError, match=status):
        klein.klein_generate("fox")
    assert json.loads(Path("logs/costs.jsonl").read_text())["status"] == status


def test_missing_cost_uses_published_estimate(respx_mock):
    setup_api(respx_mock, cost=None)
    assert klein.klein_generate("fox").cost_usd == pytest.approx(0.009)
    assert json.loads(Path("logs/costs.jsonl").read_text())["cost_source"] == "published_estimate"


def test_no_key_to_untrusted_poll_host(respx_mock):
    respx_mock.post(klein.ENDPOINT).respond(
        200,
        json={
            "id": "task",
            "polling_url": "https://evil.example/poll",
            "cost": 1,
        },
    )
    with pytest.raises(ValueError, match="polling URL"):
        klein.klein_generate("fox")


@pytest.mark.parametrize("kwargs", [{"resolution": "bad"}, {"seed": -1}, {"prompt": ""}])
def test_invalid_input(kwargs):
    with pytest.raises(ValueError):
        klein.klein_generate(**({"prompt": "fox"} | kwargs))


def test_edit_invalid_dimensions(tmp_path):
    path = tmp_path / "small.png"
    path.write_bytes(png(size=(32, 64)))
    with pytest.raises(ValueError, match="dimensions"):
        klein.klein_edit(str(path), "fox")


def test_submission_connection_error_retried(respx_mock):
    post, _, _ = setup_api(respx_mock)
    post.mock(
        side_effect=[
            httpx.ConnectError("connection failed"),
            httpx.Response(200, json={"id": "task", "polling_url": POLL, "cost": 0.9}),
        ]
    )
    klein.klein_generate("fox")
    assert post.call_count == 2


@pytest.mark.parametrize("status", ["Generating", "Reasoning", "Future status"])
def test_other_poll_statuses_continue(respx_mock, status):
    _, poll, _ = setup_api(respx_mock, [status, "Ready"])
    assert klein.klein_generate("fox").request_id == "task"
    assert poll.call_count == 2


def test_ready_response_at_deadline_is_kept(respx_mock, clock):
    _, poll, asset = setup_api(respx_mock)

    def ready_at_deadline(request):
        clock[0] = 180.0
        return httpx.Response(200, json={"status": "Ready", "result": {"sample": ASSET}})

    poll.mock(side_effect=ready_at_deadline)
    assert klein.klein_generate("fox").request_id == "task"
    assert asset.call_count == 1


def test_nonterminal_response_at_deadline_times_out(respx_mock, clock):
    _, poll, _ = setup_api(respx_mock)

    def pending_at_deadline(request):
        clock[0] = 180.0
        return httpx.Response(200, json={"status": "Generating"})

    poll.mock(side_effect=pending_at_deadline)
    with pytest.raises(TimeoutError):
        klein.klein_generate("fox")
    assert poll.call_count == 1


def test_seeded_requests_are_cached(respx_mock):
    post, _, _ = setup_api(respx_mock)
    first = klein.klein_generate("a fox", seed=7)
    second = klein.klein_generate("a fox", seed=7)
    assert post.call_count == 1
    assert second.cost_usd == 0 and second.request_id.startswith("cache:")
    assert Path(second.output_path).read_bytes() == Path(first.output_path).read_bytes()
    assert len(Path("logs/costs.jsonl").read_text().splitlines()) == 1


def test_unseeded_requests_are_not_cached(respx_mock):
    post, poll, _ = setup_api(respx_mock, statuses=["Ready", "Ready"])
    klein.klein_generate("a fox")
    klein.klein_generate("a fox")
    assert post.call_count == 2

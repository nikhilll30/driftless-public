import base64
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from anthropic import APIStatusError
from PIL import Image

from driftless import judge as module
from driftless.config import get_settings


def response(data, name="judge_edit"):
    return SimpleNamespace(
        id="msg-1",
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
        stop_reason="end_turn",
        content=[SimpleNamespace(type="text", text=json.dumps(data))],
    )


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    factory = MagicMock()
    client = factory.return_value.__enter__.return_value
    monkeypatch.setattr(module, "Anthropic", factory)
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _: None)
    return factory, client.messages.create


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "input.png"
    Image.new("RGB", (2000, 1000)).save(path)
    return str(path)


def verdict(**kwargs):
    return (
        dict(followed=True, score=8, reason="Looks right", visible_seams=False, wrong_place=False)
        | kwargs
    )


def test_judge_structured_images_costs(sdk, image):
    factory, create = sdk
    create.return_value = response(verdict(visible_seams=True, wrong_place=True))
    with module.capture_costs() as costs:
        result = module.judge(image, image, "red jacket")
    assert not result.followed and result.score == 8
    assert "[seams]" in result.reason and "[wrong_place]" in result.reason
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == get_settings().judge_model
    assert "tool_choice" not in kwargs and "tools" not in kwargs
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["output_config"]["effort"] == "low"
    for block in kwargs["messages"][0]["content"][:2]:
        decoded = Image.open(BytesIO(base64.b64decode(block["source"]["data"])))
        assert decoded.size == (768, 384)
    factory.assert_called_once_with(api_key="test-anthropic", timeout=60, max_retries=0)
    assert sum(costs) == pytest.approx((100 * 0.10 + 20 * 0.50) / 1e6)
    record = json.loads(get_settings().cost_log_path.read_text())
    assert record["input_tokens"] == 100 and record["output_tokens"] == 20
    assert record["cost_usd"] == pytest.approx(sum(costs))


@pytest.mark.parametrize("code", [429, 500, 529])
def test_retry_transient(sdk, image, code):
    _, create = sdk
    error = APIStatusError(
        "busy",
        response=httpx.Response(
            code, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body={},
    )
    create.side_effect = [error, response(verdict())]
    assert module.judge(image, image, "red jacket").followed
    assert create.call_count == 2


def test_retry_limit(sdk, image):
    _, create = sdk
    create.side_effect = APIStatusError(
        "busy",
        response=httpx.Response(
            529, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body={},
    )
    with pytest.raises(APIStatusError):
        module.judge(image, image, "red")
    assert create.call_count == 3


def test_nonretryable(sdk, image):
    _, create = sdk
    create.side_effect = APIStatusError(
        "bad",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body={},
    )
    with pytest.raises(APIStatusError):
        module.judge(image, image, "red")
    assert create.call_count == 1


@pytest.mark.parametrize("box", [[50, 50, 150, 150], [0, 0, 768, 384]])
def test_propose_padding_clamping(sdk, image, box):
    _, create = sdk
    create.return_value = response({"bbox": box}, "propose_region")
    expected = (109, 109, 412, 412) if box[0] else None
    assert module.propose_bbox(image, "red jacket") == expected


@pytest.mark.parametrize(
    "box",
    [None, [3, 4], [-1, 0, 100, 100], [5, 5, 2, 2], [0, 0, 3000, 3000], [0.5, 0, 10, 10], "bad"],
)
def test_bad_or_global_box(sdk, image, box):
    _, create = sdk
    create.return_value = response({"bbox": box}, "propose_region")
    assert module.propose_bbox(image, "change lighting") is None


def test_rewrite(sdk):
    _, create = sdk
    create.return_value = response({"prompt": "Change only the left jacket to red"}, "rewrite_edit")
    assert "left" in module.rewrite_prompt("red jacket", "wrong place")
    schema = create.call_args.kwargs["output_config"]["format"]["schema"]
    assert schema["required"] == ["prompt"]


def test_invalid_verdict_fails_closed_and_logs_usage(sdk, image):
    _, create = sdk
    create.return_value = response(verdict(score=99))
    with pytest.raises(ValueError):
        module.judge(image, image, "red")
    assert get_settings().cost_log_path.exists()


def test_missing_tool_response_fails_closed(sdk, image):
    _, create = sdk
    create.return_value = response(verdict())
    create.return_value.content = []
    with pytest.raises(ValueError, match="exactly one structured text"):
        module.judge(image, image, "red")


def test_failed_calls_log_unknown_usage(sdk, image):
    _, create = sdk
    create.side_effect = RuntimeError("transport failed")
    with pytest.raises(RuntimeError):
        module.judge(image, image, "red")
    record = json.loads(get_settings().cost_log_path.read_text())
    assert record["cost_usd"] is None and record["input_tokens"] is None
    assert record["error_type"] == "RuntimeError"


@pytest.mark.parametrize("box,global_edit", [([0, 0, 706, 384], True), ([0, 0, 614, 384], False)])
def test_large_padded_box_becomes_global(sdk, image, box, global_edit):
    _, create = sdk
    create.return_value = response({"bbox": box}, "propose_region")
    result = module.propose_bbox(image, "red jacket")
    assert (result is None) is global_edit


def test_proposal_scales_shown_pixels_to_source(sdk, tmp_path):
    _, create = sdk
    path = tmp_path / "large.png"
    Image.new("RGB", (3000, 2000)).save(path)
    create.return_value = response({"bbox": [392, 261, 784, 522]}, "propose_region")
    # Shown size is 768x512. Outward scaling gives (1531,1019,3000,2000) for this box,
    # so use a box in the shown grid: (192,128,384,256) -> (750,500,1500,1000),
    # then 8% padding adds (60,40) to each side.
    create.return_value = response({"bbox": [192, 128, 384, 256]}, "propose_region")
    assert module.propose_bbox(str(path), "red jacket") == (690, 460, 1560, 1040)
    text = create.call_args.kwargs["messages"][0]["content"][1]["text"]
    assert "768 x 512" in text and "SHOWN" in text


def test_rewrite_treats_original_as_authoritative(sdk):
    _, create = sdk
    create.return_value = response({"prompt": "fixed original"}, "rewrite_edit")
    assert module.rewrite_prompt("original", "wrong color", previous_prompt="old rewrite")
    text = create.call_args.kwargs["messages"][0]["content"][0]["text"]
    assert "authoritative" in text and "original" in text and "old rewrite" in text


def test_cache_hit_is_free(sdk, image):
    _, create = sdk
    create.return_value = response(verdict())
    module.judge(image, image, "red")
    with module.capture_costs() as costs:
        assert module.judge(image, image, "red").followed
    assert create.call_count == 1 and costs == []


def test_status_errors_are_logged_as_unbilled(sdk, image):
    _, create = sdk
    create.side_effect = APIStatusError(
        "bad",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        ),
        body={},
    )
    with pytest.raises(APIStatusError):
        module.judge(image, image, "red")
    record = json.loads(get_settings().cost_log_path.read_text())
    assert record["cost_usd"] == 0.0 and record["cost_source"] == "not_billed_error"


def test_refusal_fails_closed(sdk, image):
    _, create = sdk
    create.return_value = response(verdict())
    create.return_value.stop_reason = "refusal"
    with pytest.raises(ValueError, match="refused"):
        module.judge(image, image, "red")

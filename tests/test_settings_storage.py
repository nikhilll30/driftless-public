from unittest.mock import Mock

import pytest

from driftless.config import get_settings
from driftless.storage import data_path, get_public_url, save_bytes


def test_settings_dotenv_singleton(tmp_path, monkeypatch):
    monkeypatch.delenv("BFL_API_KEY")
    (tmp_path / ".env").write_text("BFL_API_KEY=from-file\nJUDGE_MODEL=test-model\n")
    settings = get_settings()
    assert settings.bfl_api_key.get_secret_value() == "from-file"
    assert settings.judge_model == "test-model"
    assert get_settings() is settings
    assert "from-file" not in repr(settings)


def test_save_and_traversal():
    path = save_bytes(b"image", "sessions/one.png")
    assert path.read_bytes() == b"image"
    for name in ["../outside", "/tmp/outside", "."]:
        with pytest.raises(ValueError):
            data_path(name)


def test_public_url(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    path = save_bytes(b"image", "images/one.png")
    client = Mock()
    client.generate_presigned_url.return_value = "https://s3.example/signed"
    factory = Mock(return_value=client)
    monkeypatch.setattr("driftless.storage.boto3.client", factory)
    assert get_public_url(path) == "https://s3.example/signed"
    factory.assert_called_once_with("s3", region_name="us-east-1")
    client.upload_file.assert_called_once_with(str(path), "test-bucket", "images/one.png")
    client.generate_presigned_url.assert_called_once_with(
        "get_object", Params={"Bucket": "test-bucket", "Key": "images/one.png"}, ExpiresIn=3600
    )


def test_public_url_requires_bucket():
    with pytest.raises(ValueError, match="S3_BUCKET"):
        get_public_url(save_bytes(b"image"))


def test_log_path_stable_across_working_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("COST_LOG_PATH", "shared/costs.jsonl")
    settings = get_settings()
    assert settings.cost_log_path == tmp_path / "shared/costs.jsonl"
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    assert get_settings().cost_log_path == tmp_path / "shared/costs.jsonl"

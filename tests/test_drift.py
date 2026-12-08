"""Exercise metric preprocessing with deterministic stand-ins for learned weights.

Real pretrained weights are deliberately never downloaded in unit tests.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from driftless import drift

_REAL_LOADER = drift._load_models


class Processor:
    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        assert max(images[0].size) <= 1024
        arrays = np.stack([np.asarray(image).mean(axis=(0, 1)) for image in images])
        return {"pixel_values": torch.tensor(arrays, dtype=torch.float32)}


class Dino:
    def __call__(self, pixel_values):
        assert pixel_values.device.type == "cpu"
        return SimpleNamespace(last_hidden_state=pixel_values[:, None, :])


class Perceptual:
    def __call__(self, a, b):
        assert a.device.type == "cpu"
        return ((a - b) ** 2).mean(dim=1, keepdim=True)


@pytest.fixture(autouse=True)
def models(monkeypatch):
    monkeypatch.setattr(drift, "_load_models", lambda: (Processor(), Dino(), Perceptual()))


def score(tmp_path, a, b, bbox=(16, 16, 48, 48)):
    before, after = tmp_path / "before.png", tmp_path / "after.png"
    Image.fromarray(a).save(before)
    Image.fromarray(b).save(after)
    return drift.drift_score(str(before), str(after), bbox)


def test_identical(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    result = score(tmp_path, a, a)
    assert result.dino_similarity == pytest.approx(1)
    assert result.lpips_outside == 0
    assert result.ssim_outside == 1
    assert result.pixel_identical_outside is True


def test_inside_only(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[16:48, 16:48] = [255, 0, 0]
    result = score(tmp_path, a, b)
    assert result.lpips_outside == 0
    assert result.ssim_outside == 1
    assert result.pixel_identical_outside is True
    assert result.dino_similarity < 1


def test_global_change(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    b = np.zeros_like(a)
    b[:] = [230, 10, 30]
    result = score(tmp_path, a, b)
    assert result.lpips_outside > 0
    assert result.ssim_outside < 1
    assert result.pixel_identical_outside is False
    assert result.dino_similarity < 1


def test_no_bbox(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    result = score(tmp_path, a, a, bbox=None)
    assert result.lpips_outside is None
    assert result.ssim_outside is None
    assert result.pixel_identical_outside is None


def test_large_inside_change_no_resampling_leak(tmp_path):
    a = np.full((1200, 1600, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[100:700, 200:900] = 255
    result = score(tmp_path, a, b, (200, 100, 900, 700))
    assert result.lpips_outside == 0
    assert result.ssim_outside == 1
    assert result.pixel_identical_outside is True


def test_pixel_identity_precedes_resize(tmp_path):
    a = np.full((1200, 1600, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[1199, 1599] = 101
    assert score(tmp_path, a, b).pixel_identical_outside is False


def test_invalid_box(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    with pytest.raises(ValueError, match="bbox"):
        score(tmp_path, a, a, (0, 0, 80, 80))


def test_models_load_once_on_cpu(monkeypatch):
    from unittest.mock import Mock

    import lpips
    from transformers import AutoImageProcessor, AutoModel

    # Restore the real cached loader hidden by the per-test metric stand-ins.
    loader = _REAL_LOADER
    loader.cache_clear()
    drift._build_models.cache_clear()
    processor = Mock()
    dino = Mock()
    dino.to.return_value = dino
    dino.eval.return_value = dino
    perceptual = Mock()
    perceptual.to.return_value = perceptual
    perceptual.eval.return_value = perceptual
    load_processor = Mock(return_value=processor)
    load_dino = Mock(return_value=dino)
    load_lpips = Mock(return_value=perceptual)
    monkeypatch.setattr(AutoImageProcessor, "from_pretrained", load_processor)
    monkeypatch.setattr(AutoModel, "from_pretrained", load_dino)
    monkeypatch.setattr(lpips, "LPIPS", load_lpips)
    try:
        assert loader() == (processor, dino, perceptual)
        assert loader() == (processor, dino, perceptual)
        load_processor.assert_called_once_with("facebook/dinov2-small")
        load_dino.assert_called_once_with("facebook/dinov2-small")
        load_lpips.assert_called_once_with(net="alex", spatial=True)
        dino.to.assert_called_once_with("cpu")
        perceptual.to.assert_called_once_with("cpu")
        dino.eval.assert_called_once_with()
        perceptual.eval.assert_called_once_with()
    finally:
        loader.cache_clear()


def test_outside_scores_not_diluted_by_box_area(tmp_path):
    a = np.full((256, 256, 3), 100, dtype=np.uint8)
    b = np.full_like(a, 150)
    small = score(tmp_path, a, b, (112, 112, 144, 144))
    large = score(tmp_path, a, b, (32, 32, 224, 224))
    assert large.lpips_outside == pytest.approx(small.lpips_outside, rel=0.01)
    assert large.ssim_outside == pytest.approx(small.ssim_outside, abs=0.02)


def test_full_box_has_no_outside_measurement(tmp_path):
    a = np.full((64, 64, 3), 100, dtype=np.uint8)
    result = score(tmp_path, a, a, (0, 0, 64, 64))
    assert result.lpips_outside is None and result.ssim_outside is None

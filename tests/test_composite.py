import numpy as np
import pytest
from PIL import Image

from driftless.composite import composite_region


def test_optional_composite(tmp_path):
    source, edited = tmp_path / "source.png", tmp_path / "edited.png"
    Image.new("RGB", (64, 64), (50, 50, 50)).save(source)
    Image.new("RGB", (64, 64), (180, 180, 180)).save(edited)
    output = composite_region(str(source), str(edited), (8, 4, 40, 20))
    expected = np.full((64, 64, 3), 50, dtype=np.uint8)
    expected[4:20, 8:40] = 180
    assert np.array_equal(np.array(Image.open(output)), expected)
    assert np.array_equal(np.array(Image.open(source)), np.full_like(expected, 50))
    with pytest.raises(ValueError, match="bbox"):
        composite_region(str(source), str(edited), (0, 0, 100, 100))
    Image.new("RGB", (80, 64)).save(edited)
    with pytest.raises(ValueError, match="dimensions"):
        composite_region(str(source), str(edited), (0, 0, 10, 10))


def test_feathered_composite_keeps_outside_identical(tmp_path):
    source, edited = tmp_path / "source.png", tmp_path / "edited.png"
    Image.new("RGB", (64, 64), (0, 0, 0)).save(source)
    Image.new("RGB", (64, 64), (200, 200, 200)).save(edited)
    box = (10, 10, 50, 50)
    out = np.array(Image.open(composite_region(str(source), str(edited), box, feather=4)))
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:50, 10:50] = True
    assert (out[~mask] == 0).all()
    assert (out[30, 30] == 200).all()
    # The border fades in: edge pixel is partially blended, deeper pixels more so.
    assert 0 < out[10, 30, 0] < out[12, 30, 0] < 200

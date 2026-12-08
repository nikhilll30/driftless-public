"""Opt-in region compositing, separate from raw model calls."""
from io import BytesIO

import numpy as np
from PIL import Image

from driftless.klein import BBox, validate_bbox
from driftless.storage import save_bytes


def composite_region(source_path: str, edited_path: str, bbox: BBox, feather: int = 0) -> str:
    """Copy a half-open rectangle onto the source; require matching dimensions.

    With feather > 0 the edited pixels fade in over `feather` pixels *inside* the box, which
    hides hard seams while keeping every pixel outside the box bit-identical to the source.
    """
    with Image.open(source_path) as image:
        source = image.convert("RGB")
    with Image.open(edited_path) as image:
        edited = image.convert("RGB")
    if source.size != edited.size:
        raise ValueError("Composite images must have matching dimensions")
    validate_bbox(bbox, source.size)
    if feather <= 0:
        source.paste(edited.crop(bbox), bbox)
        result = source
    else:
        x0, y0, x1, y1 = bbox
        ys, xs = np.mgrid[y0:y1, x0:x1]
        # Distance in pixels to the nearest box edge (0 on the border row/column).
        distance = np.minimum(np.minimum(xs - x0, x1 - 1 - xs), np.minimum(ys - y0, y1 - 1 - ys))
        alpha = np.clip((distance + 1) / (feather + 1), 0.0, 1.0)[..., None]
        src = np.asarray(source, dtype=np.float32)
        out = src.copy()
        region = np.asarray(edited, dtype=np.float32)[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = src[y0:y1, x0:x1] * (1 - alpha) + region * alpha
        result = Image.fromarray(np.rint(out).astype(np.uint8))
    output = BytesIO()
    result.save(output, format="PNG")
    return str(save_bytes(output.getvalue()))


def feather_for(bbox: BBox) -> int:
    """Default seam feather: 4% of the box's shorter side, at least 2 pixels."""
    x0, y0, x1, y1 = bbox
    return max(2, round(0.04 * min(x1 - x0, y1 - y0)))

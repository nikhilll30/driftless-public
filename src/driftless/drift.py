"""CPU drift metrics. Learned model weights load once, on first use."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image

from driftless.klein import BBox, validate_bbox


@dataclass
class DriftScore:
    dino_similarity: float  # Global cosine similarity, clipped to [0, 1].
    lpips_outside: float | None
    ssim_outside: float | None
    pixel_identical_outside: bool | None


_MODELS_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _load_models() -> tuple[Any, Any, Any]:
    # The lock makes the background warm-up and a first edit share one load.
    with _MODELS_LOCK:
        return _build_models()


@lru_cache(maxsize=1)
def _build_models() -> tuple[Any, Any, Any]:
    import lpips
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to("cpu").eval()
    perceptual = lpips.LPIPS(net="alex", spatial=True).to("cpu").eval()
    return processor, dino, perceptual


def drift_score(before_path: str, after_path: str, bbox: BBox | None = None) -> DriftScore:
    """Compare aligned RGB images; outside metrics are None without a bbox.

    Bbox is in original before-image pixels. Pixel identity is measured before
    resizing, so resampling cannot hide a change or bleed an inside edit outside.
    Learned metrics use a common image size with max side 1024.
    """
    # Imported here so the web server starts in seconds; torch loads on the first edit.
    import torch
    from skimage.metrics import structural_similarity
    from torch.nn import functional as F

    with Image.open(before_path) as image:
        before = image.convert("RGB")
    with Image.open(after_path) as image:
        after = image.convert("RGB")
    original_size = before.size
    aligned_after = after.resize(original_size, Image.Resampling.LANCZOS)
    original_a, original_b = np.array(before), np.array(aligned_after)
    identical: bool | None = None
    if bbox is not None:
        validate_bbox(bbox, original_size)
        x0, y0, x1, y1 = bbox
        original_a[y0:y1, x0:x1] = 0
        original_b[y0:y1, x0:x1] = 0
        identical = before.size == after.size and bool(np.array_equal(original_a, original_b))

    scale = min(1.0, 1024 / max(original_size))
    size = (max(1, round(original_size[0] * scale)), max(1, round(original_size[1] * scale)))
    before = before.resize(size, Image.Resampling.LANCZOS)
    after = after.resize(size, Image.Resampling.LANCZOS)
    processor, dino, perceptual = _load_models()
    with torch.inference_mode():
        inputs = processor(images=[before, after], return_tensors="pt")
        embeddings = dino(**inputs).last_hidden_state[:, 0]
        similarity = float(F.cosine_similarity(embeddings[0:1], embeddings[1:2]).item())
        similarity = min(1.0, max(0.0, similarity))
        if bbox is None:
            return DriftScore(similarity, None, None, None)
        # Mask before resampling AND after it: prevents edge leakage from the bbox.
        a = np.array(Image.fromarray(original_a).resize(size, Image.Resampling.LANCZOS))
        b = np.array(Image.fromarray(original_b).resize(size, Image.Resampling.LANCZOS))
        sx, sy = size[0] / original_size[0], size[1] / original_size[1]
        x0, y0, x1, y1 = bbox
        left, top = math.floor(x0 * sx), math.floor(y0 * sy)
        right, bottom = math.ceil(x1 * sx), math.ceil(y1 * sy)
        a[top:bottom, left:right] = 0
        b[top:bottom, left:right] = 0
        outside = np.ones((size[1], size[0]), dtype=bool)
        outside[top:bottom, left:right] = False
        if not outside.any():
            return DriftScore(similarity, None, None, identical)
        # AlexNet needs sufficient spatial extent. SSIM also requires >=3 pixels.
        if min(size) < 3:
            raise ValueError("Images must be at least 3 pixels per side for SSIM")
        tensors = torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2).float() / 127.5 - 1
        if min(size) < 64:
            tensors = F.interpolate(
                tensors,
                size=(max(64, size[1]), max(64, size[0])),
                mode="bilinear",
                align_corners=False,
            )
        distance_map = perceptual(tensors[0:1], tensors[1:2])
        map_mask = F.interpolate(
            torch.from_numpy(outside).float()[None, None],
            size=distance_map.shape[-2:],
            mode="nearest",
        ).bool()
        lpips_value = float(distance_map[map_mask].mean().item())
        window = min(7, min(size) if min(size) % 2 else min(size) - 1)
        _, ssim_map = structural_similarity(
            a, b, channel_axis=2, data_range=255, win_size=window, full=True
        )
        ssim = float(ssim_map[outside].mean())
    return DriftScore(similarity, lpips_value, ssim, identical)

"""Validated local manifest shared by dataset building and evaluations."""

from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from driftless.klein import BBox, validate_bbox


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    category: Literal["portrait", "product", "scene"]
    path: str
    prompt: str
    seed: StrictInt = Field(ge=0, le=4294967295)
    instruction: str
    reference_bbox: BBox
    chain: list[str] = Field(min_length=5, max_length=5)


def load_manifest(path: Path) -> list[Case]:
    cases = [
        Case.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate case IDs")
    for case in cases:
        image_path = Path(case.path)
        if not image_path.is_file():
            raise ValueError(f"Missing image for {case.id}: {image_path}")
        with Image.open(image_path) as image:
            validate_bbox(case.reference_bbox, image.size)
    return cases

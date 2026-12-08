"""Generate the fixed synthetic dataset; invoked only by owner dispatch."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from driftless.judge import propose_bbox
from driftless.klein import klein_generate
from evals.manifest import Case
from evals.prompts import PROMPTS


def build_dataset(n: int = 16, root: Path = Path("evals")) -> dict[str, object]:
    """Generate n images. A failing prompt is skipped with a reason instead of ending the run."""
    if not 1 <= n <= 50:
        raise ValueError("n must be between 1 and 50")
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    built, skipped, cost = 0, [], 0.0
    # Write progressively so a failed paid run retains its completed manifest rows.
    with (root / "manifest.jsonl").open("w") as manifest:
        for prompt in PROMPTS[:n]:
            try:
                result = klein_generate(prompt.prompt, resolution="1K", seed=prompt.seed)
                spent = getattr(result, "cost_usd", 0)
                cost += float(spent) if isinstance(spent, int | float) else 0.0
                path = images / f"{prompt.id}.jpg"
                with Image.open(result.output_path) as image:
                    rgb = image.convert("RGB")
                if rgb.size != (1024, 1024):
                    side = min(rgb.size)
                    left, top = (rgb.width - side) // 2, (rgb.height - side) // 2
                    rgb = rgb.crop((left, top, left + side, top + side)).resize(
                        (1024, 1024), Image.Resampling.LANCZOS
                    )
                rgb.save(path, format="JPEG", quality=95)
                bbox = propose_bbox(str(path), prompt.instruction)
                if bbox is None:
                    raise ValueError("no local reference region proposed")
            except Exception as exc:
                skipped.append({"id": prompt.id, "reason": f"{type(exc).__name__}: {exc}"[:200]})
                continue
            case = Case(**(asdict(prompt) | {"path": path.as_posix(), "reference_bbox": bbox}))
            manifest.write(case.model_dump_json() + "\n")
            manifest.flush()
            built += 1
    summary: dict[str, object] = {"built": built, "skipped": skipped, "generation_usd": cost}
    (root / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=16)
    args = parser.parse_args()
    summary = build_dataset(args.n)
    print(json.dumps(summary, indent=2))
    if not summary["built"]:
        raise SystemExit("No dataset images were built")


if __name__ == "__main__":
    main()

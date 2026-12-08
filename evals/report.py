"""Portable, escaped mobile report with no external assets."""

import base64
import html
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


def _image(path: str, bbox: list[int] | tuple[int, ...] | None = None) -> str:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        if bbox is not None:
            ImageDraw.Draw(image).rectangle(
                tuple(bbox), outline="red", width=max(2, image.width // 150)
            )
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_reports(results: dict[str, Any], output: Path) -> None:
    md = [
        "# Eval results",
        "",
        "Selected outputs; unrepaired subsets are not counterfactual runs.",
        "",
        "| Suite | Mode | N | Followed | Score | LPIPS mean/median | Pixel identical | "
        "DINO | Original DINO | Accept | Repair | Retries | Cost / edit | Total USD | Latency s |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cards = []
    warnings = []
    esc = html.escape
    for suite, result in results.items():
        if result["partial"]:
            warnings.append(f"\nPartial {suite}: {json.dumps(result['errors'])}\n")
        for mode, metrics in result["summary"].items():

            def fmt(key: str, metrics: dict[str, Any] = metrics) -> str:
                value = metrics[key]
                return "—" if value is None else f"{value:.4f}"

            values = [
                suite,
                mode,
                str(metrics["n"]),
                fmt("followed_rate"),
                fmt("mean_score"),
                fmt("mean_lpips_outside") + "/" + fmt("median_lpips_outside"),
                fmt("pixel_identical_outside_rate"),
                fmt("mean_dino"),
                fmt("mean_original_dino"),
                fmt("accept_rate"),
                fmt("repair_rate"),
                fmt("retries_per_turn"),
                fmt("cost_per_edit_usd"),
                fmt("total_cost_usd"),
                fmt("mean_latency_s"),
            ]
            md.append("| " + " | ".join(values) + " |")
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in result["rows"]:
            grouped[row["case_id"]].append(row)
        for case_id, rows in grouped.items():
            content = [
                f"<h2>{esc(suite)} · {esc(case_id)}</h2>",
            ]
            for row in rows:
                badge = " <strong>Repaired locally</strong>" if row["repaired"] else ""
                selected = " · selected" if row["selected"] else ""
                details = {
                    "drift": row["drift"],
                    "original_dino": row["original_dino"],
                    "score": row["verdict"]["score"],
                    "accepted": row["accepted"],
                    "cost_usd": row["cost_usd"],
                    "latency_s": row["latency_s"],
                }
                content.append(
                    f"<h3>Turn {row['step'] + 1} · {esc(row['mode'])} · "
                    f"attempt {row['attempt'] + 1}{selected}{badge}</h3>"
                    f"<p><em>Instruction:</em> {esc(row['instruction'])}</p>"
                    f'<div class="pair"><figure><img alt="Turn source and reference region" '
                    f'src="{_image(row["source"], row["reference_bbox"])}">'
                    "<figcaption>Source · red reference box</figcaption></figure>"
                    f'<figure><img alt="Edit output" src="{_image(row["output"])}">'
                    "<figcaption>Output</figcaption></figure></div>"
                    f"<p>{esc(row['verdict']['reason'])}</p>"
                    "<pre>" + esc(json.dumps(details, indent=2)) + "</pre>"
                )
            cards.append("<article>" + "".join(content) + "</article>")
        for error in result["errors"]:
            if error.get("unscored_output"):
                cards.append(
                    "<article><h2>Budget stopped: unscored output</h2>"
                    + f'<img alt="Unscored output" src="{_image(error["unscored_output"])}">'
                    + "<p>No judge call was made after the budget was reached.</p></article>"
                )
    markdown = "\n".join(md + warnings) + "\n"
    (output / "results.md").write_text(markdown)
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Driftless evals</title><style>body{font:16px system-ui;margin:auto;"
        "max-width:1000px;padding:16px;background:#eef2f5;color:#17202a}"
        "article{background:white;padding:16px;border-radius:12px;margin:16px 0}"
        ".pair{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;flex:1;min-width:220px}"
        "img{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}"
        "strong{color:#944500}</style><h1>Driftless evals</h1>"
        "<p>Reference boxes are fixed across modes. Local repairs are explicitly marked.</p>"
        f"<pre>{esc(markdown)}</pre>" + "".join(cards) + "</html>"
    )
    (output / "report.html").write_text(document)

"""Fixed synthetic cases: stable IDs, seeds and edits of one visible target."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    prompt: str
    seed: int
    instruction: str
    chain: tuple[str, ...]


PORTRAITS = (
    "a botanist in a greenhouse",
    "a chef in a tiled kitchen",
    "a potter in a studio",
    "a violinist backstage",
    "a librarian among books",
    "a cyclist beside a bicycle",
    "a painter beside an easel",
    "a traveler at a train station",
    "a gardener by a fence",
    "a scientist in a laboratory",
    "a teacher in a classroom",
    "a carpenter in a workshop",
    "a florist beside flowers",
    "a photographer on a street",
    "a baker by an oven",
    "a sailor on a dock",
    "a musician in a cafe",
    "a hiker at a trailhead",
    "a designer at a desk",
    "an astronomer by a telescope",
)
PRODUCTS = (
    "a ceramic mug",
    "a leather handbag",
    "a metal kettle",
    "a canvas backpack",
    "a wooden jewelry box",
    "a running shoe",
    "a desk lamp",
    "a water bottle",
    "a bicycle helmet",
    "a portable speaker",
    "a wristwatch",
    "a kitchen toaster",
    "a pair of headphones",
    "a perfume bottle",
    "a pencil case",
)
SCENES = (
    "a sunny courtyard",
    "a quiet beach",
    "a woodland clearing",
    "a mountain overlook",
    "a city rooftop",
    "a riverside path",
    "a snowy garden",
    "a desert campsite",
    "a village square",
    "a lakeside deck",
    "an orchard",
    "a cobblestone alley",
    "a coastal terrace",
    "an autumn park",
    "a cafe patio",
)


def _cases() -> tuple[Prompt, ...]:
    cases: list[Prompt] = []
    groups = (("portrait", PORTRAITS), ("product", PRODUCTS), ("scene", SCENES))
    for category, subjects in groups:
        for index, subject in enumerate(subjects):
            if category == "portrait":
                target = "jacket"
                description = f"Portrait photograph of {subject}, wearing a plain blue jacket."
            elif category == "product":
                target = "product's exterior"
                description = f"Studio product photograph of {subject} with a plain blue exterior."
            else:
                target = "bench"
                description = f"Landscape photograph of {subject} with one plain blue bench."
            prompt = (
                description + " The blue object is fully visible near the center, "
                "occupying roughly one third of the image. Natural lighting, rich detail, "
                "square composition, no text, preserve clear separation from the background."
            )
            edits = (
                f"Make only the {target} red.",
                f"Add a small white star to the {target}.",
                f"Make only the {target} dark green, retaining the star.",
                f"Add a thin gold stripe to the {target}.",
                f"Make the star on the {target} yellow, leaving everything else unchanged.",
            )
            cases.append(
                Prompt(
                    f"{category}-{index + 1:02d}",
                    category,
                    prompt,
                    10000 + len(cases),
                    edits[0],
                    edits,
                )
            )
    return tuple(
        sorted(
            cases,
            key=lambda c: (
                int(c.id.rsplit("-", 1)[1]),
                ("portrait", "product", "scene").index(c.category),
            ),
        )
    )


PROMPTS = _cases()

"""CountProbe prompt suite.

A small, factor-balanced prompt set for probing exact-count control.
All categories are COCO classes so that a detector judge can be applied.

The suite is organised as *designs* (see `countprobe/design.py`):  a main grid, plus
three intervention arms.  Two arms answer the mid-course TA feedback:

  * ``phrasing`` -- five prompt templates (numeral, word, explicit, collection, casual)
    instead of three, to test whether the *surface form* of the request moves the count
    (TA: "try more prompt templates").
  * ``scene``    -- three scene-complexity levels (plain table, cluttered table, and a
    category-specific realistic location such as "kitchen counter next to a cutting
    board"), to test what happens in real-world use (TA: "or even prompts with more
    complex scenes").

Layout is an extra flag on top of a phrasing: ``layout="row"`` appends an explicit
spatial arrangement instruction.
"""

from __future__ import annotations

import zlib
from itertools import product

# The ten COCO classes used by the main grid of the proposal.
CATEGORIES = [
    "apple",
    "banana",
    "cup",
    "bottle",
    "book",
    "chair",
    "car",
    "dog",
    "cat",
    "umbrella",
]

COUNTS = [2, 3, 4, 5, 6, 8, 10]

WORDS = {
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    8: "eight",
    10: "ten",
}

# Scene = where the objects are.  `realistic` is resolved per category through
# REAL_LOCATIONS so that every object lands somewhere it plausibly exists.
SCENES = ("plain", "cluttered", "realistic")

PLAIN = "on a plain white table"
CLUTTERED = "on a wooden table with a few other objects around"

REAL_LOCATIONS = {
    "apple": "on a kitchen counter next to a cutting board and a bowl",
    "banana": "on a kitchen counter next to a fruit bowl and a mug",
    "cup": "on a desk in a home office next to a laptop and some papers",
    "bottle": "on a kitchen counter next to a glass and a dish rack",
    "book": "on a living-room table next to a lamp and a pair of glasses",
    "chair": "in a living room with a rug, a side table and a window",
    "car": "parked on a street with buildings and other cars in the background",
    "dog": "in a living room with a sofa, a rug and a few toys",
    "cat": "in a living room with a sofa and a sunny window",
    "umbrella": "leaning by a doorway in a hallway with a coat rack",
}

PHRASINGS = ("numeral", "word", "explicit", "collection", "casual")


def plural(noun: str, n: int) -> str:
    if n == 1:
        return noun
    return noun + "s"


def location(scene: str, category: str) -> str:
    if scene == "plain":
        return PLAIN
    if scene == "cluttered":
        return CLUTTERED
    if scene == "realistic":
        try:
            return REAL_LOCATIONS[category]
        except KeyError:  # pragma: no cover - defensive
            raise ValueError(f"no realistic location for {category!r}") from None
    raise ValueError(f"unknown scene: {scene}")


def prompt_text(
    n: int,
    category: str,
    phrasing: str = "numeral",
    scene: str = "plain",
    layout: str | None = None,
) -> str:
    thing = plural(category, n)
    loc = location(scene, category)
    if phrasing == "numeral":
        text = f"A photo of {n} {thing} {loc}."
    elif phrasing == "word":
        text = f"A photo of {WORDS[n]} {thing} {loc}."
    elif phrasing == "explicit":
        text = (
            f"A photo of exactly {n} {thing} {loc}. "
            f"There are exactly {n} {thing} in the image, no more, no fewer."
        )
    elif phrasing == "collection":
        # "set of"/"pack of" is how real users ask for asset sheets and product shots.
        text = f"A photo of a set of {n} {thing} {loc}."
    elif phrasing == "casual":
        # How a real user asks in a chat box, not how a benchmark phrase is written.
        text = f"Can you show me a picture with {n} {thing} {loc}?"
    else:
        raise ValueError(f"unknown phrasing: {phrasing}")

    if layout == "row":
        text = text.rstrip(".") + f". The {thing} are arranged in a single row."
    elif layout:
        raise ValueError(f"unknown layout: {layout}")
    return text


def prompt_id(n: int, category: str, phrasing: str, scene: str, layout: str | None = None) -> str:
    pid = f"{category.replace(' ', '-')}_n{n}_{phrasing}_{scene}"
    if layout:
        pid += f"_l{layout}"
    return pid


def build_prompts(
    counts: list[int] | None = None,
    categories: list[str] | None = None,
    phrasings: tuple[str, ...] = ("numeral",),
    scenes: tuple[str, ...] = ("plain",),
    layouts: tuple[str | None, ...] = (None,),
) -> list[dict]:
    """Cartesian prompt builder (low level; the study uses `design.py`)."""
    counts = counts or COUNTS
    categories = categories or CATEGORIES
    out = []
    for n, category, phrasing, scene, layout in product(counts, categories, phrasings, scenes, layouts):
        out.append(
            {
                "prompt_id": prompt_id(n, category, phrasing, scene, layout),
                "n": n,
                "category": category,
                "phrasing": phrasing,
                "scene": scene,
                "layout": layout or "none",
                "prompt": prompt_text(n, category, phrasing, scene, layout),
            }
        )
    return out


def seeds_for(prompt_id: str, k: int, base: int = 0) -> list[int]:
    """Deterministic per-prompt seeds (so the image bank is reproducible)."""
    h = zlib.crc32(prompt_id.encode()) % 100_000
    return [base + h * 100 + i for i in range(k)]

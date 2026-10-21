"""CountProbe prompt suite.

A small, factor-balanced prompt set for probing exact-count control.
All categories are COCO classes so that a detector judge can be applied.
"""

from __future__ import annotations

import zlib
from itertools import product

CATEGORIES = [
    "apple",
    "banana",
    "orange",
    "cup",
    "bottle",
    "book",
    "chair",
    "car",
    "dog",
    "cat",
    "teddy bear",
    "umbrella",
]

COUNTS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]

SCENES = {
    "plain": "on a plain white table",
    "cluttered": "on a cluttered wooden table with other objects around",
}

WORDS = {
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    10: "ten",
    12: "twelve",
}


def plural(noun: str, n: int) -> str:
    if n == 1:
        return noun
    return noun + "s"


def prompt_text(n: int, category: str, phrasing: str, scene: str) -> str:
    thing = plural(category, n)
    where = SCENES[scene]
    if phrasing == "numeral":
        return f"A photo of {n} {thing} {where}."
    if phrasing == "word":
        return f"A photo of {WORDS[n]} {thing} {where}."
    if phrasing == "explicit":
        if n == 1:
            return f"A photo of exactly one {category} {where}, no other {thing}."
        return (
            f"A photo of exactly {n} {thing} {where}. "
            f"There are exactly {n} {thing} in the image, no more, no fewer."
        )
    raise ValueError(f"unknown phrasing: {phrasing}")


def build_prompts(
    counts: list[int] | None = None,
    categories: list[str] | None = None,
    phrasings: tuple[str, ...] = ("numeral", "word", "explicit"),
    scenes: tuple[str, ...] = ("plain",),
) -> list[dict]:
    counts = counts or COUNTS
    categories = categories or CATEGORIES
    out = []
    for n, category, phrasing, scene in product(counts, categories, phrasings, scenes):
        out.append(
            {
                "prompt_id": f"{category.replace(' ', '-')}_n{n}_{phrasing}_{scene}",
                "n": n,
                "category": category,
                "phrasing": phrasing,
                "scene": scene,
                "prompt": prompt_text(n, category, phrasing, scene),
            }
        )
    return out


def seeds_for(prompt_id: str, k: int, base: int = 0) -> list[int]:
    """Deterministic per-prompt seeds (so the image bank is reproducible)."""
    h = zlib.crc32(prompt_id.encode()) % 100_000
    return [base + h * 100 + i for i in range(k)]

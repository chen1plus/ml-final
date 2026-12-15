"""The study design: which prompts get how many seeds.

Four arms, one image bank.  The main grid carries the headline reliability analysis;
the three intervention arms answer the mid-course TA feedback and RQ4.

  main     10 categories x 7 counts x numeral x plain table         k = 16
  phrasing  10 categories x {4,8} x 4 extra templates x plain       k = 8
  scene     10 categories x {4,8} x {cluttered, realistic}          k = 8
  layout    10 categories x {4,8} x numeral x plain + "single row"  k = 8

The reference cell (numeral, plain, N in {4,8}) is already covered by `main` at k = 16,
so the intervention arms only add the cells they are about.  Study coverage is
2,240 images on SD1.5 (all four arms: 1,120 main + 640 phrasing + 320 scene + 160
layout) and 560 images on SDXL (main arm only, k = 8), 2,800 images in total.  A
prompt that appears in two arms is generated once, with the larger k.
"""

from __future__ import annotations

from countprobe.prompts import COUNTS, build_prompts

DESIGNS: dict[str, dict] = {
    "main": {
        "counts": list(COUNTS),
        "phrasings": ("numeral",),
        "scenes": ("plain",),
        "layouts": (None,),
        "seeds": 16,
        "question": "Does the generated count track the requested number, and is the "
        "error prompt-structural or seed-level?",
    },
    # TA: "try more prompt templates ... to measure how prompts affect the number of
    # objects in generated images in real-world use."
    "phrasing": {
        "counts": [4, 8],
        "phrasings": ("word", "explicit", "collection", "casual"),
        "scenes": ("plain",),
        "layouts": (None,),
        "seeds": 8,
        "question": "Does the surface form of the request move the count?",
    },
    # TA: "or even prompts with more complex scenes."
    "scene": {
        "counts": [4, 8],
        "phrasings": ("numeral",),
        "scenes": ("cluttered", "realistic"),
        "layouts": (None,),
        "seeds": 8,
        "question": "Does scene complexity cost count fidelity in real-world use?",
    },
    "layout": {
        "counts": [4, 8],
        "phrasings": ("numeral",),
        "scenes": ("plain",),
        "layouts": ("row",),
        "seeds": 8,
        "question": "Can an explicit spatial hint change the count?",
    },
}

ARM_ORDER = ("main", "phrasing", "scene", "layout")


def study_prompts(designs: tuple[str, ...] | None = None) -> list[dict]:
    """Every prompt in the study, deduplicated, with its seed budget and arms."""
    names = tuple(designs) if designs else ARM_ORDER
    merged: dict[str, dict] = {}
    for name in names:
        if name not in DESIGNS:
            raise ValueError(f"unknown design {name!r}; choose from {sorted(DESIGNS)}")
        spec = DESIGNS[name]
        for row in build_prompts(
            counts=spec["counts"],
            phrasings=spec["phrasings"],
            scenes=spec["scenes"],
            layouts=spec["layouts"],
        ):
            pid = row["prompt_id"]
            if pid in merged:
                merged[pid]["designs"].append(name)
                merged[pid]["seeds"] = max(merged[pid]["seeds"], spec["seeds"])
            else:
                merged[pid] = {**row, "designs": [name], "seeds": spec["seeds"]}
    return list(merged.values())


def describe(designs: tuple[str, ...] | None = None) -> str:
    names = tuple(designs) if designs else ARM_ORDER
    prompts = study_prompts(names)
    images = sum(p["seeds"] for p in prompts)
    lines = [
        f"{'arm':9s} {'prompts':>8s} {'seeds':>6s}  question",
        "-" * 78,
    ]
    for name in names:
        spec = DESIGNS[name]
        n_prompts = len(
            build_prompts(
                counts=spec["counts"],
                phrasings=spec["phrasings"],
                scenes=spec["scenes"],
                layouts=spec["layouts"],
            )
        )
        lines.append(f"{name:9s} {n_prompts:8d} {spec['seeds']:6d}  {spec['question']}")
    lines.append("-" * 78)
    lines.append(f"{'total':9s} {len(prompts):8d} {'':6s}  {images} unique images per model")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())

"""Pick the audit sample: images to be counted by hand, stratified by requested count.

Sampling is even over the requested counts (the TA asked for the detector's accuracy
*stratified by object count*), round-robin over categories so that no single object
dominates a stratum, and restricted to the main arm so that the sample is not
contaminated by the intervention cells.

  python -m scripts.make_label_sample --model sd15 --total 200
  python -m scripts.make_label_sample --model sdxl --total 200 --append

Writes `results/labels/sample_<model>.csv` with the columns the labeling sheet and
`countprobe.audit` expect (no `annotator` / `human_count`: those are filled by the
annotator).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLS = ["image_id", "image", "prompt_id", "model", "n", "category", "seed",
        "phrasing", "scene", "layout"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--model", default="sd15")
    ap.add_argument("--total", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="append to sample_all.csv")
    ap.add_argument("--out", default="")
    ap.add_argument("--from-design", action="store_true",
                    help="build the sample from the design, even if images do not exist yet")
    args = ap.parse_args()

    if args.from_design:
        from countprobe.design import study_prompts
        from countprobe.prompts import seeds_for

        rows = []
        for p in study_prompts(("main",)):
            for seed in seeds_for(p["prompt_id"], p["seeds"]):
                rows.append({**p, "model": args.model, "seed": seed,
                             "image": str(Path(args.run) / "images" / args.model
                                          / f"{p['prompt_id']}_s{seed}.png")})
        man = pd.DataFrame(rows)
    else:
        man = pd.read_json(Path(args.run) / f"manifest_{args.model}.jsonl", lines=True)
    man = man[man["phrasing"] == "numeral"]
    man = man[(man["scene"] == "plain") & (man["layout"] == "none")]

    ns = sorted(man["n"].unique())
    per = args.total / len(ns)
    quotas = {n: int(round(per)) for n in ns}
    # Give the rounding remainder to the largest strata-neutral counts.
    short = args.total - sum(quotas.values())
    for n in ns[: abs(short)]:
        quotas[n] += 1 if short > 0 else -1

    picks = []
    for n in ns:
        sub = man[man["n"] == n].sort_values(["category", "seed"])
        if not len(sub):
            continue
        by_cat = [g for _, g in sub.groupby("category")]
        need = min(quotas[n], len(sub))  # a stratum can be small in a partial run
        i = 0
        while need > 0:
            for g in by_cat:
                if need == 0:
                    break
                row = g.iloc[i % len(g)]
                picks.append(row)
                need -= 1
            i += 1
    sample = pd.DataFrame(picks).drop_duplicates(subset=["image"])
    sample = sample.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    sample.insert(0, "image_id", range(len(sample)))

    out = Path(args.out) if args.out else Path("results/labels") / f"sample_{args.model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    sample[COLS].to_csv(out, index=False)
    print(f"{len(sample)} images -> {out}")
    print(sample.groupby("n").size().to_string())

    if args.append:
        allp = Path("results/labels") / "sample.csv"
        frames = [sample[COLS]]
        if allp.exists():
            prev = pd.read_csv(allp)
            prev = prev[prev["model"] != args.model]  # replace this model's rows
            frames.insert(0, prev)
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(subset=["image"]).reset_index(drop=True)
        combined["image_id"] = range(len(combined))
        combined.to_csv(allp, index=False)
        print(f"-> {len(combined)} images in {allp}")


if __name__ == "__main__":
    main()

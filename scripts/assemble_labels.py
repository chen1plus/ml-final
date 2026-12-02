"""Assemble `labels.csv` from raw per-image counts.

The annotator's output is the smallest possible thing: `image_id,human_count` (plus an
optional `error_types` column). This joins it to the sample sheet so that the labeling
step cannot silently mismatch columns, and so the file that `countprobe.audit` reads is
generated rather than typed.

  python -m scripts.assemble_labels --raw results/labels/raw_A.csv \\
      --sample results/labels/sample.csv --annotator A --out results/labels/labels.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SCHEMA = ["image", "prompt_id", "model", "n", "category", "seed",
          "phrasing", "scene", "layout", "annotator", "human_count"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/labels/raw_A.csv")
    ap.add_argument("--sample", default="results/labels/sample.csv")
    ap.add_argument("--annotator", default="A")
    ap.add_argument("--out", default="results/labels/labels.csv")
    ap.add_argument("--append", action="store_true", help="keep rows of other annotators")
    args = ap.parse_args()

    raw = pd.read_csv(args.raw)
    sample = pd.read_csv(args.sample)
    if "image_id" not in raw or "human_count" not in raw:
        raise SystemExit("raw file needs the columns image_id,human_count")

    raw = raw.dropna(subset=["human_count"])
    raw["human_count"] = pd.to_numeric(raw["human_count"], errors="coerce")
    raw = raw.dropna(subset=["human_count"]).astype({"human_count": int})
    dup = raw["image_id"].duplicated()
    if dup.any():
        print(f"warning: {int(dup.sum())} duplicate image_id rows, keeping the last")
        raw = raw.drop_duplicates("image_id", keep="last")

    merged = raw.merge(sample, on="image_id", how="left", validate="one_to_one")
    missing = merged["image"].isna()
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} image_id values are not in {args.sample}")
    merged["annotator"] = args.annotator
    out_df = merged[SCHEMA].sort_values(["model", "n", "image_id"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out.exists():
        prev = pd.read_csv(out)
        prev = prev[prev["annotator"] != args.annotator]
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(out, index=False)
    print(f"{len(out_df)} labeled rows ({args.annotator}) -> {out}")
    print(out_df.groupby(["model", "n"]).size().to_string())


if __name__ == "__main__":
    main()

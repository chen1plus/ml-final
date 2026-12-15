"""Assemble `labels.csv` from raw per-image counts and their sample mapping.

The annotator's output from the blind sheet is `image_id,annotator,human_count`
(`image_id,human_count` is also accepted; `annotator` then comes from
`--annotator`).  This script joins each raw file to the sample CSV that maps
`image_id` -> original image + prompt metadata, so the labeling step cannot
silently mismatch columns and the file `countprobe.audit` reads is generated
rather than typed.

`image_id` is only unique inside one sample file.  The two per-model samples
(`sample_sd15.csv`, `sample_sdxl.csv`) both start at 0, so pair every raw file
with the sample it was labeled from — `--raw` and `--sample` are repeatable (or
comma-separated) and must be given the same number of times:

  # The 400-image audit sample as collected (SD1.5 raw_A, SDXL raw_B, annotator A)
  python -m scripts.assemble_labels \
      --raw results/labels/raw_A.csv --sample results/labels/sample_sd15.csv \
      --raw results/labels/raw_B.csv --sample results/labels/sample_sdxl.csv \
      --annotator A --out results/labels/labels.csv

  # A single blind sheet built from a combined sample.csv (globally unique ids)
  python -m scripts.assemble_labels --raw downloaded.csv \
      --sample results/labels/sample.csv --out results/labels/labels.csv

Single `--raw`/`--sample` defaults remain `raw_A.csv` + `sample.csv`.  Every
`image_id` in a raw file must map to exactly one sample row (duplicates or
unknown ids are errors), raw files may not be reused across pairs, and the
combined table may not contain duplicate `(image, annotator)` rows.  When the
raw CSV carries a non-empty `annotator` column it takes precedence per row;
otherwise `--annotator` is used.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SCHEMA = ["image", "prompt_id", "model", "n", "category", "seed",
          "phrasing", "scene", "layout", "annotator", "human_count"]
META_COLUMNS = [c for c in SCHEMA if c not in ("annotator", "human_count")]
SAMPLE_REQUIRED = ["image_id"] + META_COLUMNS


def _flatten(values: list[str] | None, default: str) -> list[str]:
    """Expand repeatable and/or comma-separated CLI path values."""
    if not values:
        return [default]
    out: list[str] = []
    for value in values:
        out.extend(part.strip() for part in str(value).split(",") if part.strip())
    if not out:
        return [default]
    return out


def assemble(raw_paths: list[str], sample_paths: list[str], annotator: str) -> pd.DataFrame:
    """Join each raw file to its paired sample and return the contract rows."""
    if len(raw_paths) != len(sample_paths):
        raise SystemExit(
            f"--raw and --sample must be paired 1:1 (got {len(raw_paths)} raw file(s) "
            f"and {len(sample_paths)} sample file(s)); repeat both for each model"
        )
    resolved = [Path(p).resolve() for p in raw_paths]
    if len(set(resolved)) != len(resolved):
        raise SystemExit(
            "--raw files must be distinct across pairs; the same raw file cannot be "
            "joined to two different samples"
        )

    parts: list[pd.DataFrame] = []
    for raw_path, sample_path in zip(raw_paths, sample_paths):
        raw = pd.read_csv(raw_path)
        sample = pd.read_csv(sample_path)
        if "image_id" not in raw.columns or "human_count" not in raw.columns:
            raise SystemExit(f"{raw_path}: raw file needs the columns image_id,human_count")
        missing_sample = [c for c in SAMPLE_REQUIRED if c not in sample.columns]
        if missing_sample:
            raise SystemExit(
                f"{sample_path}: sample file is missing required column(s) {missing_sample}; "
                f"expected {SAMPLE_REQUIRED}"
            )
        if sample["image_id"].duplicated().any():
            dup = sample.loc[sample["image_id"].duplicated(), "image_id"].head(5).tolist()
            raise SystemExit(f"{sample_path}: duplicate image_id in sample ({dup}); "
                             "image_id must map to exactly one image")
        if sample["image"].duplicated().any():
            dup = sample.loc[sample["image"].duplicated(), "image"].head(3).tolist()
            raise SystemExit(f"{sample_path}: duplicate image entries ({dup})")

        raw = raw.copy()
        raw = raw.dropna(subset=["human_count"])
        raw["human_count"] = pd.to_numeric(raw["human_count"], errors="coerce")
        raw = raw.dropna(subset=["human_count"]).astype({"human_count": int})
        if raw.empty:
            raise SystemExit(f"{raw_path}: no rows with a numeric human_count")
        dup = raw["image_id"].duplicated()
        if dup.any():
            examples = raw.loc[dup, "image_id"].head(5).tolist()
            raise SystemExit(
                f"{raw_path}: {int(dup.sum())} duplicate image_id row(s) ({examples}); "
                "each image_id must map to exactly one count"
            )
        if "annotator" in raw.columns:
            raw["annotator"] = raw["annotator"].fillna("").astype(str).str.strip()
        else:
            raw["annotator"] = ""

        merged = raw.merge(
            sample[["image_id"] + META_COLUMNS],
            on="image_id",
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        missing = merged["_merge"] == "left_only"
        if missing.any():
            examples = merged.loc[missing, "image_id"].head(5).tolist()
            raise SystemExit(
                f"{raw_path}: {int(missing.sum())} image_id value(s) not in {sample_path} "
                f"(first: {examples}); pair each raw file with the sample it was labeled from"
            )
        merged = merged.drop(columns=["_merge"])
        blank = merged["annotator"].astype(str).str.strip() == ""
        if blank.any():
            fallback = annotator.strip()
            if not fallback:
                raise SystemExit(
                    f"{raw_path}: rows have no annotator and --annotator is empty"
                )
            merged.loc[blank, "annotator"] = fallback
        parts.append(merged)

    combined = pd.concat(parts, ignore_index=True)
    dup = combined.duplicated(subset=["image", "annotator"])
    if dup.any():
        examples = combined.loc[dup, ["image", "annotator"]].head(3).to_dict("records")
        raise SystemExit(
            f"duplicate (image, annotator) rows after joining ({examples}); "
            "check that paired raw/sample files do not overlap"
        )
    return combined.sort_values(["model", "n", "image_id"])[SCHEMA].reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Join raw image_id,human_count files to their sample CSV(s) and write labels.csv."
    )
    ap.add_argument("--raw", action="append", default=None,
                    help="raw counts CSV (repeatable / comma-separated); "
                         "pair each with its --sample")
    ap.add_argument("--sample", action="append", default=None,
                    help="sample mapping CSV (repeatable / comma-separated), in the "
                         "same order as --raw")
    ap.add_argument("--annotator", default="A",
                    help="fallback annotator for raw rows without an annotator column")
    ap.add_argument("--out", default="results/labels/labels.csv")
    ap.add_argument("--append", action="store_true",
                    help="keep rows of other annotators already in --out")
    args = ap.parse_args(argv)

    raw_paths = _flatten(args.raw, "results/labels/raw_A.csv")
    sample_paths = _flatten(args.sample, "results/labels/sample.csv")
    out_df = assemble(raw_paths, sample_paths, args.annotator)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    annotators = sorted(out_df["annotator"].astype(str).unique().tolist())
    if args.append and out.exists():
        prev = pd.read_csv(out)
        prev = prev[~prev["annotator"].astype(str).isin(annotators)]
        out_df = pd.concat([prev, out_df], ignore_index=True)
    out_df.to_csv(out, index=False, lineterminator="\n")  # same bytes on Windows
    print(f"{len(out_df)} labeled rows (annotator(s): {', '.join(annotators)}) -> {out}")
    print(out_df.groupby(["model", "n"]).size().to_string())


if __name__ == "__main__":
    main()

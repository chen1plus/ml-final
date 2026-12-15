"""Build captioned contact sheets for inspection, figures and sanity checks.

Each tile is captioned with the requested N (and seed/category, plus model when
the run has several), so these sheets are **not blind** and are not the labeler
of record.  They are a viewing aid for checking an image bank or making figure
grids.  For blind human counting use `countprobe.label_tool` (HTML sheet) or
`scripts/make_label_sheets.py` (PNG sheets captioned only with image_id and
category).

`countprobe.generate` writes one manifest per model (`manifest_<model>.jsonl`),
so by default the manifests under `--run` are auto-discovered; pass `--manifest`
explicitly (repeatable, or comma-separated) to choose files, and `--model` to
restrict the rows when several models are present.

  python -m countprobe.contact_sheet --run results/study --n 6 \
      --out results/study/sheet_n6.png
  python -m countprobe.contact_sheet --manifest results/study/manifest_sd15.jsonl \
      --n 6 --out results/study/sheet_sd15_n6.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def find_manifests(run: Path, explicit: list[str]) -> list[Path]:
    """Explicit manifests if given, else manifest_*.jsonl under run (legacy fallback)."""
    if explicit:
        paths = []
        for item in explicit:
            for part in str(item).split(","):
                part = part.strip()
                if part:
                    paths.append(Path(part))
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"manifest file(s) not found: {missing}")
        return paths
    paths = sorted(run.glob("manifest_*.jsonl"))
    if not paths:
        legacy = run / "manifest.jsonl"
        if legacy.exists():
            paths = [legacy]
    if not paths:
        raise SystemExit(
            f"no manifest_*.jsonl under {run} (and no manifest.jsonl); "
            "pass --manifest <file> or check --run"
        )
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Build captioned (non-blind) contact sheets.")
    ap.add_argument("--run", default="results/study", help="run dir containing manifest_<model>.jsonl")
    ap.add_argument("--manifest", action="append", default=[],
                    help="manifest JSONL file (repeatable or comma-separated); "
                         "default: discover manifest_*.jsonl under --run")
    ap.add_argument("--model", default="", help="only rows of this model (default: all)")
    ap.add_argument("--n", type=int, default=0, help="0 = all requested counts")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--thumb", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    paths = find_manifests(Path(args.run), args.manifest)
    rows = []
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if args.model:
        rows = [r for r in rows if str(r.get("model", "")) == args.model]
    if args.n:
        rows = [r for r in rows if int(r.get("n", -1)) == args.n]
    if not rows:
        raise SystemExit(
            f"no images selected from {[str(p) for p in paths]} "
            f"(model={args.model or 'any'}, n={args.n or 'any'})"
        )
    rows.sort(key=lambda r: (int(r.get("n", 0)), str(r.get("category", "")),
                             int(r.get("seed", 0)), str(r.get("model", ""))))

    cols = min(args.cols, len(rows))
    nrows = (len(rows) + cols - 1) // cols
    tile = args.thumb
    label_h = 18
    sheet = Image.new("RGB", (cols * tile, nrows * (tile + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(rows):
        img = Image.open(r["image"]).convert("RGB").resize((tile, tile))
        x, y = (i % cols) * tile, (i // cols) * (tile + label_h)
        sheet.paste(img, (x, y))
        caption = f"N={r['n']} s{r['seed']} {r['category']}"
        if r.get("model"):
            caption = f"{r['model']} {caption}"
        draw.text((x + 4, y + tile + 3), caption, fill="black")
    if args.out:
        out = Path(args.out)
    else:
        suffix = f"_{args.model}" if args.model else ""
        out = Path(args.run) / (f"sheet{suffix}_n{args.n}.png" if args.n else f"sheet{suffix}_all.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

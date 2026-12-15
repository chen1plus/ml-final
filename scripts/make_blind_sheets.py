"""Build blind labeling sheets for the 400-image audit sample.

Each sheet is a 3x3 grid. Under every image it prints only the image id and the
category (for example "#0004  chair"). The requested count N is never shown, and
you never need to open the original files, whose names contain N.

Usage (from any folder):
  python make_blind_sheets.py --sample sample.csv --images "D:\\path\\to\\images" --out sheets

--images is the folder your teammate sent. Sub-folders are searched too; the only
requirement is that SD1.5 and SDXL images sit in folders named 'sd15' and 'sdxl'.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "arial.ttf",                                   # Windows
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
)


def load_font(size: int):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="results/labels/sample.csv from the repo")
    ap.add_argument("--images", required=True, help="folder that contains the PNG files")
    ap.add_argument("--out", default="sheets")
    ap.add_argument("--per-sheet", type=int, default=9)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--thumb", type=int, default=512)
    args = ap.parse_args()

    with open(args.sample, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    # SD1.5 and SDXL images share file names, so the key is (model folder, file name),
    # e.g. ("sd15", "dog_n2_numeral_plain_s7245001.png"). Deeper layouts are fine.
    index = {}
    for p in Path(args.images).rglob("*.png"):
        index.setdefault((p.parent.name, p.name), p)

    def key(r):
        return (Path(r["image"]).parent.name, Path(r["image"]).name)

    missing = [r for r in rows if key(r) not in index]
    if missing:
        print(f"WARNING: {len(missing)} of {len(rows)} images were not found. Their tiles will be grey.")
        print("  missing image ids:", ", ".join(r["image_id"] for r in missing[:30]),
              "..." if len(missing) > 30 else "")
        print("  SD1.5 and SDXL images must sit in folders named 'sd15' and 'sdxl' (anywhere under --images).")
    else:
        print(f"All {len(rows)} images found.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols, tile, pad, label_h = args.cols, args.thumb, 8, 48
    nrows = (args.per_sheet + cols - 1) // cols
    face = load_font(34)

    count = 0
    for start in range(0, len(rows), args.per_sheet):
        chunk = rows[start:start + args.per_sheet]
        sheet = Image.new("RGB", (cols * (tile + pad) + pad,
                                  nrows * (tile + pad + label_h) + pad), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            x = pad + (i % cols) * (tile + pad)
            y = pad + (i // cols) * (tile + pad + label_h)
            src = index.get(key(r))
            if src is not None:
                img = Image.open(src).convert("RGB").resize((tile, tile), Image.LANCZOS)
            else:
                img = Image.new("RGB", (tile, tile), "#cccccc")
            sheet.paste(img, (x, y))
            draw.rectangle([x, y + tile, x + tile, y + tile + label_h], fill="#f2f2f2")
            draw.text((x + 10, y + tile + 6), f"#{int(r['image_id']):04d}  {r['category']}",
                      fill="black", font=face)
        sheet.save(out / f"sheet_{start // args.per_sheet:03d}.png")
        count += 1
    print(f"{len(rows)} images -> {count} sheets in {out.resolve()}")


if __name__ == "__main__":
    main()

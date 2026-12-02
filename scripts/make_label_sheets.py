"""Build blind contact sheets for human counting of the audit sample.

The audit needs a reference that does not come from the detector, so the sheets hide
the requested count N: an annotator who knows "this asked for ten apples" tends to
find ten apples. Each tile carries only the category and its image id, and the id
maps back to the row in `sample.csv`.

  python -m scripts.make_label_sheets --sample results/labels/sample.csv \\
      --out results/labels/sheets --per-sheet 9 --thumb 512
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="results/labels/sample.csv")
    ap.add_argument("--out", default="results/labels/sheets")
    ap.add_argument("--per-sheet", type=int, default=9, help="tiles per sheet (3x3 by default)")
    ap.add_argument("--thumb", type=int, default=512)
    ap.add_argument("--cols", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.sample)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cols = args.cols
    rows = (args.per_sheet + cols - 1) // cols
    tile, pad, label_h = args.thumb, 6, 34
    face = font(26)

    sheets = []
    for start in range(0, len(df), args.per_sheet):
        chunk = df.iloc[start : start + args.per_sheet]
        sheet = Image.new(
            "RGB",
            (cols * (tile + pad) + pad, rows * (tile + pad + label_h) + pad),
            "white",
        )
        draw = ImageDraw.Draw(sheet)
        for i, (_, row) in enumerate(chunk.iterrows()):
            x = pad + (i % cols) * (tile + pad)
            y = pad + (i // cols) * (tile + pad + label_h)
            try:
                img = Image.open(row["image"]).convert("RGB").resize((tile, tile), Image.LANCZOS)
            except FileNotFoundError:
                img = Image.new("RGB", (tile, tile), "#dddddd")
            sheet.paste(img, (x, y))
            draw.rectangle([x, y + tile, x + tile, y + tile + label_h], fill="#f2f2f2")
            draw.text((x + 6, y + tile + 4), f"#{row['image_id']:04d}  {row['category']}",
                      fill="black", font=face)
        path = out / f"sheet_{start // args.per_sheet:03d}.png"
        sheet.save(path)
        sheets.append(path)
    print(f"{len(df)} images -> {len(sheets)} sheets in {out}")


if __name__ == "__main__":
    main()

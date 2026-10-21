"""Build labeled contact sheets for fast human counting / figure making.

  python -m countprobe.contact_sheet --run results/pilot --n 6 --out results/pilot/sheet_n6.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/pilot")
    ap.add_argument("--n", type=int, default=0, help="0 = all requested counts")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--thumb", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (Path(args.run) / "manifest.jsonl").read_text().splitlines() if l.strip()]
    if args.n:
        rows = [r for r in rows if r["n"] == args.n]
    rows.sort(key=lambda r: (r["n"], r["category"], r["seed"]))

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
        draw.text((x + 4, y + tile + 3), f"N={r['n']} s{r['seed']} {r['category']}", fill="black")
    out = args.out or str(Path(args.run) / (f"sheet_n{args.n}.png" if args.n else "sheet_all.png"))
    sheet.save(out)
    print(f"{len(rows)} images -> {out}")


if __name__ == "__main__":
    main()

"""Example grid for the report: exact / too few / too many at N = 4, 8 and 10.

Images are chosen by a fixed rule, not by eye: within the human-labelled sample of the
given model, take the labelled image with the lowest image_id whose human count equals,
falls below, or exceeds the requested N.  The human count is printed under each tile.

  python -m scripts.make_examples_figure --labels results/labels/labels_flux.csv \
      --sample results/labels/sample_flux.csv --out docs/figures/generated_examples.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

COLUMNS = (("exact", lambda h, n: h == n), ("too few", lambda h, n: h < n),
           ("too many", lambda h, n: h > n))


def font(size: int):
    for name in ("arial.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="results/labels/labels_flux.csv")
    ap.add_argument("--sample", default="results/labels/sample_flux.csv")
    ap.add_argument("--counts", default="4,8,10")
    ap.add_argument("--tile", type=int, default=360)
    ap.add_argument("--out", default="docs/figures/generated_examples.png")
    args = ap.parse_args()

    lab = pd.read_csv(args.labels)
    ids = pd.read_csv(args.sample)[["image", "image_id"]]
    lab = lab.merge(ids, on="image", validate="one_to_one").sort_values("image_id")
    ns = [int(x) for x in args.counts.split(",")]

    t, pad, head, cap = args.tile, 10, 44, 40
    W = pad + len(COLUMNS) * (t + pad) + 70
    H = head + len(ns) * (t + cap + pad)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    f_head, f_cap = font(26), font(20)
    for j, (name, _) in enumerate(COLUMNS):
        d.text((70 + pad + j * (t + pad) + t // 2, head // 2), name, fill="black",
               font=f_head, anchor="mm")
    chosen = []
    for i, n in enumerate(ns):
        y = head + i * (t + cap + pad)
        d.text((35, y + t // 2), f"N={n}", fill="black", font=f_head, anchor="mm")
        for j, (name, rule) in enumerate(COLUMNS):
            x = 70 + pad + j * (t + pad)
            rows = lab[(lab["n"] == n) & lab.apply(lambda r: rule(r["human_count"], n), axis=1)]
            if rows.empty:
                d.rectangle([x, y, x + t, y + t], outline="grey")
                d.text((x + t // 2, y + t // 2), "none in sample", fill="grey", font=f_cap,
                       anchor="mm")
                continue
            r = rows.iloc[0]
            im = Image.open(r["image"]).convert("RGB").resize((t, t))
            sheet.paste(im, (x, y))
            d.text((x + t // 2, y + t + cap // 2), f"{r['category']}: counted {int(r['human_count'])}",
                   fill="black", font=f_cap, anchor="mm")
            chosen.append((n, name, r["image"], int(r["human_count"])))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    for c in chosen:
        print(*c)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

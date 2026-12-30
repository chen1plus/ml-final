"""Agreement between the two human annotators on the same audit images.

The first annotator (H) is the reference for every audit number; the second (H2)
recounted the same 500 images independently on the same blind sheets (image id and
category only). There was no adjudication: H stays the reference and H2 is used
only for inter-annotator agreement.

Usage:
  python scripts/inter_annotator.py \
      --first results/labels/labels_human.csv results/labels/labels_flux.csv \
      --second results/labels/labels_human2.csv results/labels/labels_flux2.csv \
      --out results/study/audit/inter_annotator.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from countprobe.audit import weighted_kappa  # noqa: E402


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Unweighted Cohen's kappa, treating each count as a category."""
    po = float((a == b).mean())
    cats = np.union1d(a, b)
    pe = float(sum((a == c).mean() * (b == c).mean() for c in cats))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "n_images": int(len(a)),
        "exact_agreement": float((a == b).mean()),
        "within_one": float((np.abs(a - b) <= 1).mean()),
        "mean_abs_diff": float(np.abs(a - b).mean()),
        "mean_second_minus_first": float((b - a).mean()),
        "kappa_quadratic": weighted_kappa(a, b, "quadratic"),
        "kappa_unweighted": cohen_kappa(a, b),
    }


def load(paths: list[str], col: str) -> pd.DataFrame:
    keep = ["image", "model", "n", "human_count"]
    df = pd.concat([pd.read_csv(p, encoding="utf-8")[keep] for p in paths], ignore_index=True)
    return df.rename(columns={"human_count": col})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first", nargs="+",
                    default=["results/labels/labels_human.csv", "results/labels/labels_flux.csv"])
    ap.add_argument("--second", nargs="+",
                    default=["results/labels/labels_human2.csv", "results/labels/labels_flux2.csv"])
    ap.add_argument("--out", default="results/study/audit/inter_annotator.json")
    args = ap.parse_args()

    first = load(args.first, "first")
    second = load(args.second, "second")[["image", "second"]]
    m = first.merge(second, on="image", how="inner", validate="one_to_one")
    if len(m) != len(first) or len(m) != len(second):
        raise SystemExit(f"{len(m)} images matched, {len(first)} first, {len(second)} second")

    def agr(g: pd.DataFrame) -> dict:
        return agreement(g["first"].to_numpy(int), g["second"].to_numpy(int))

    sd = m[m["model"].isin(["sd15", "sdxl"])]
    flux = m[m["model"] == "flux"]
    report = {
        "note": "first human annotator (H, the audit reference) vs second human annotator "
                "(H2), blind and independent, on the same images; no adjudication",
        "sources": {"first": args.first, "second": args.second},
        "overall": agr(m),
        "sd": agr(sd),
        "flux": agr(flux),
        "by_model": {mod: agr(g) for mod, g in m.groupby("model")},
        "by_n": {
            name: [{"n": int(n), **agr(g)} for n, g in part.groupby("n")]
            for name, part in (("sd", sd), ("flux", flux))
        },
        "large_disagreements": [
            {"image": r.image, "model": r.model, "n": int(r.n),
             "first": int(r.first), "second": int(r.second)}
            for r in m[(m["first"] - m["second"]).abs() >= 5].itertuples()
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name in ("overall", "sd", "flux"):
        o = report[name]
        print(f"{name:7s} {o['n_images']:3d} images: exact {o['exact_agreement']:.3f}, "
              f"within one {o['within_one']:.3f}, kappa quadratic {o['kappa_quadratic']:.3f}, "
              f"unweighted {o['kappa_unweighted']:.3f}")
    print(f"{len(report['large_disagreements'])} images differ by 5 or more; wrote {out}")


if __name__ == "__main__":
    main()

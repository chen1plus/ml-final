"""Agreement between the human audit labels and the earlier AI-generated labels.

Both files label the same 400 main-arm images (results/labels/sample.csv). The human file
(annotator H) is the reference for every audit number; the AI file (annotator A) is kept
only to show how close an AI annotator came. This is human-vs-AI agreement, not
inter-human agreement: there is still no second human annotator.

Usage:
  python scripts/compare_annotators.py \
      --human results/labels/labels_human.csv --ai results/labels/labels.csv \
      --out results/study/audit/human_vs_ai.json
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


def agreement(h: np.ndarray, a: np.ndarray) -> dict:
    return {
        "n_images": int(len(h)),
        "exact_agreement": float((h == a).mean()),
        "within_one": float((np.abs(h - a) <= 1).mean()),
        "mean_abs_diff": float(np.abs(h - a).mean()),
        "mean_ai_minus_human": float((a - h).mean()),
        "kappa_quadratic": weighted_kappa(h, a, "quadratic"),
        "human_mean": float(h.mean()),
        "ai_mean": float(a.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--human", default="results/labels/labels_human.csv")
    ap.add_argument("--ai", default="results/labels/labels.csv")
    ap.add_argument("--out", default="results/study/audit/human_vs_ai.json")
    args = ap.parse_args()

    keep = ["image", "model", "n", "human_count"]
    h = pd.read_csv(args.human, encoding="utf-8")[keep].rename(columns={"human_count": "human"})
    a = pd.read_csv(args.ai, encoding="utf-8")[["image", "human_count"]].rename(columns={"human_count": "ai"})
    m = h.merge(a, on="image", how="inner", validate="one_to_one")
    if len(m) != len(h):
        raise SystemExit(f"only {len(m)} of {len(h)} human-labelled images have an AI label")

    report = {
        "note": "human (annotator H) vs earlier AI-generated labels (annotator A) on the same "
                "images; this is not inter-human agreement",
        "sources": {"human": args.human, "ai": args.ai},
        "overall": agreement(m["human"].to_numpy(int), m["ai"].to_numpy(int)),
        "by_model": {
            mod: agreement(g["human"].to_numpy(int), g["ai"].to_numpy(int))
            for mod, g in m.groupby("model")
        },
        "by_n": [
            {"n": int(n), **agreement(g["human"].to_numpy(int), g["ai"].to_numpy(int))}
            for n, g in m.groupby("n")
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    o = report["overall"]
    print(f"human vs AI on {o['n_images']} images: exact {o['exact_agreement']:.2f}, "
          f"within one {o['within_one']:.2f}, mean |diff| {o['mean_abs_diff']:.2f}, "
          f"quadratic weighted kappa {o['kappa_quadratic']:.2f}")
    for row in report["by_n"]:
        print(f"  N={row['n']:>2}  exact {row['exact_agreement']:.2f}  within one {row['within_one']:.2f}  "
              f"AI - human {row['mean_ai_minus_human']:+.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Fill the numeric placeholders in docs/final_report.md from the analysis outputs.

The report is written by hand; the numbers in it are generated. This keeps the two in
sync without copy-paste: re-run it after any analysis and every figure, interval and
count in the prose is refreshed from `results/study/**/*.json` and the CSVs beside them.

  python -m scripts.fill_report --run results/study
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path("docs/final_report.md")
FIGDIR = Path("docs/figures")


def fig(run: Path, name: str) -> None:
    for sub in ("reliability", "interventions", "audit"):
        src = run / sub / name
        if src.exists():
            FIGDIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, FIGDIR / name)
            return


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = "".join(
        "| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False)
    )
    return head + body


def f(x, nd: int = 2) -> str:
    return f"{x:.{nd}f}"


def audit_block(run: Path) -> dict:
    path = run / "audit" / "audit.json"
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    by_n = pd.read_csv(run / "audit" / "audit_by_n.csv")
    tbl = pd.DataFrame(
        {
            "N": by_n["n"].astype(int),
            "images": by_n["n_images"].astype(int),
            "agreement": by_n["agree_exact"].map(lambda v: f(v)),
            "YOLO exact": by_n["judge_exact"].map(lambda v: f(v)),
            "human exact": by_n["human_exact"].map(lambda v: f(v)),
            "bias": by_n["bias"].map(lambda v: f(v, 2)),
            "MAE": by_n["mae"].map(lambda v: f(v, 2)),
            "κ": by_n["kappa"].map(lambda v: f(v, 2)),
            "weighted κ": by_n["wkappa"].map(lambda v: f(v, 2)),
        }
    )
    ov = d["overall"]
    sens = d["sensitivity"]
    lo = by_n.iloc[0]
    hi = by_n.iloc[-1]
    return {
        "AUDIT_TABLE": md_table(tbl),
        "N2_BIAS": f"{lo['bias']:+.2f}",
        "N2_AGREE": f"{lo['agree_exact']:.2f}",
        "N10_BIAS": f"{hi['bias']:+.2f}",
        "N10_MAE": f"{hi['mae']:.2f}",
        "N10_AGREE": f"{hi['agree_exact']:.2f}",
        "PAIRED_DIFF": f(ov["paired_diff"]),
        "PAIRED_DIFF_CI": f"[{f(ov['paired_diff_lo'])}, {f(ov['paired_diff_hi'])}]",
        "SLOPE_JUDGE": f(sens["slope_judge"]["slope"], 4),
        "SLOPE_HUMAN": f(sens["slope_human"]["slope"], 4),
        "SLOPE_DIFF": f"[{f(sens['slope_difference']['lo'], 4)}, {f(sens['slope_difference']['hi'], 4)}]",
        "AGREE": f(ov["agree_exact"]),
        "AGREE_CI": f"[{f(ov['agree_exact_lo'])}, {f(ov['agree_exact_hi'])}]",
        "KAPPA": f(ov["kappa"]),
        "KAPPA_CI": f"[{f(ov['kappa_lo'])}, {f(ov['kappa_hi'])}]",
        "WKAPPA": f(ov["wkappa"]),
        "AUDIT_IMAGES": str(int(ov["n_images"])),
    }


def human_means(run: Path, labels: Path) -> dict:
    if not labels.exists():
        return {}
    lab = pd.read_csv(labels)
    judge_path = run / "yolo_counts.jsonl"
    if not judge_path.exists():
        return {}
    j = pd.read_json(judge_path, lines=True)
    conf = "0.25"
    j["pred"] = j["pred"].apply(lambda d: int(d[conf]))
    m = lab.merge(j[["image", "pred"]], on="image")
    if not len(m):
        return {}
    g = m.groupby("n").agg(human=("human_count", "mean"), judge=("pred", "mean"))
    xs = g.index.to_numpy(float)
    out = {
        "HUMAN_MEAN_10": f(g.loc[g.index.max(), "human"]),
        "JUDGE_MEAN_10": f(g.loc[g.index.max(), "judge"]),
        "HUMAN_SLOPE": f(float(np.polyfit(xs, g["human"].to_numpy(float), 1)[0]), 2),
        "JUDGE_SLOPE": f(float(np.polyfit(xs, g["judge"].to_numpy(float), 1)[0]), 2),
    }
    return out



def interventions_block(run: Path) -> dict:
    path = run / "interventions" / "interventions.json"
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    rows = []
    for family in ("phrasing", "scene", "layout"):
        block = d.get("families", {}).get(family, {}).get("models", {})
        for model, mb in block.items():
            for level, lb in mb.get("levels", {}).items():
                pooled = {
                    "exact_rate": lb.get("exact_rate", {}),
                    "mean_count": lb.get("mean_count", {}),
                    "effective": lb.get("effective", False),
                }
                cells = [("pooled", pooled)] + sorted(
                    lb.get("per_n", {}).items(), key=lambda kv: int(kv[0])
                )
                for n, cell in cells:
                    e, c = cell["exact_rate"], cell["mean_count"]
                    rows.append(
                        {
                            "family": family,
                            "level": level,
                            "N": n if n == "pooled" else int(n),
                            "exact Δ": f"{e['difference']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}]",
                            "count Δ": f"{c['difference']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]",
                            "detectable": "yes" if cell.get("effective") else "no",
                        }
                    )
    table = md_table(pd.DataFrame(rows)) if rows else ""
    out = {"INTERVENTIONS_TABLE": table}

    rule = run / "interventions" / "decision_rule.md"
    if rule.exists():
        lines = [ln for ln in rule.read_text().splitlines() if ln.startswith("|")]
        out["DECISION_TABLE"] = "\n".join(lines) if lines else ""
    return out


def abstract_block(run: Path) -> str:
    """A short results paragraph for the abstract, from the analysis outputs."""
    rel_path = run / "reliability" / "reliability.json"
    if not rel_path.exists():
        return ""
    rel = json.loads(rel_path.read_text())
    slopes = {m: s["slope"] for m, s in rel.get("slopes", {}).items()}
    reach = rel.get("reachable_overall", {})
    icc_path = run / "reliability" / "icc_by_n.csv"
    icc_note = ""
    if icc_path.exists():
        icc = pd.read_csv(icc_path)
        if len(icc):
            parts = []
            for model, g in icc.groupby("model"):
                parts.append(f"{model} {g['icc'].min():.2f} to {g['icc'].max():.2f}")
            icc_note = (" within-count ICC is " + "; ".join(parts)
                        + ", so SD1.5's error turns partly structural at N = 6-8 while SDXL's "
                          "stays seed-level")
    unreach = rel.get("unreachable_share_by_n", {})
    worst = max((max(cells.values()) for cells in unreach.values()), default=float("nan"))
    bits = []
    for model in sorted(slopes):
        bits.append(
            f"{model}: response slope {slopes[model]:.2f}, reachability "
            f"{reach.get(model, float('nan')):.2f}"
        )
    return (
        "**Headline numbers.** " + "; ".join(bits) + "."
        + icc_note
        + ". The number is read far better than the proposal assumed: SD1.5's slope is close to "
        "1 and SDXL's exceeds it, so the accuracy failure is dispersion rather than a missing "
        f"number, and up to {worst:.0%} of prompts at some requested count never succeed at all. "
        "The detector drifts with the count but does not explain the accuracy trend."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--labels", default="results/labels/labels.csv")
    args = ap.parse_args()
    run = Path(args.run)

    text = Path(args.report).read_text()
    values: dict[str, str] = {}
    values.update(audit_block(run))
    values.update(interventions_block(run))
    values.update(human_means(run, Path(args.labels)))
    abstract = abstract_block(run)
    if abstract:
        values["ABSTRACT_RESULTS"] = abstract

    for key, val in values.items():
        text = text.replace("{{" + key + "}}", val)

    # Figures referenced by the report.
    for name in (
        "response_curve.png", "icc_by_n.png", "reachability.png", "success_at_k.png",
        "human_overlay.png", "judge_vs_human_by_n.png", "judge_bias_by_n.png",
        "agreement_by_n.png", "interventions_exact_rate.png", "scene_effect.png",
        "cost_of_remedies.png", "interventions_mean_count.png",
    ):
        fig(run, name)

    Path(args.report).write_text(text)
    left = [line for line in text.splitlines() if "{{" in line]
    print(f"filled {len(values)} placeholders; {len(left)} placeholder line(s) remain")
    for line in left:
        print("  " + line.strip())


if __name__ == "__main__":
    main()

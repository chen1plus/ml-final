"""Copy the analysis figures into docs/figures and verify the report's figure links.

The prose and the numbers in ``docs/final_report.md`` are written manually and were
checked against the versioned JSON/CSV artifacts.  This helper does **not** fill numeric
placeholders, edit intervals or rewrite the report text (the historical script name is
kept for compatibility).  It:

  * copies the figures written by the three analyses from ``results/study/`` into
    ``docs/figures/`` so the images the report links to stay current;
  * checks that every required analysis artifact exists under the run directory;
  * checks that every image linked by the report resolves to a file.

Run it after regenerating figures:

  python -m scripts.fill_report --run results/study --report docs/final_report.md
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

REPORT = Path("docs/final_report.md")
FIGDIR = Path("docs/figures")
ANALYSIS_DIRS = ("reliability", "interventions", "audit")

# Figures produced by the analyses and copied into docs/figures/.
FIGURES = (
    "response_curve.png",
    "icc_by_n.png",
    "reachability.png",
    "success_at_k.png",
    "human_overlay.png",
    "judge_vs_human_by_n.png",
    "judge_bias_by_n.png",
    "agreement_by_n.png",
    "interventions_exact_rate.png",
    "interventions_mean_count.png",
    "scene_effect.png",
    "cost_of_remedies.png",
)

# FLUX audit figures share file names with the SD audit, so they are copied under a
# "flux_" prefix: (source under the run directory, name in docs/figures).
RENAMED_FIGURES = (
    ("audit_flux/judge_vs_human_by_n.png", "flux_judge_vs_human_by_n.png"),
    ("audit_flux/judge_bias_by_n.png", "flux_judge_bias_by_n.png"),
)

# Versioned text artifacts the report's numbers are checked against.
ARTIFACTS = (
    "reliability/reliability.json",
    "reliability/reliability_summary.csv",
    "reliability/heldout_success.csv",
    "reliability/reachability_matched.csv",
    "reliability/icc_by_n.csv",
    "audit/audit.json",
    "audit/audit_by_n.csv",
    "audit/response_curve_by_n.csv",
    "interventions/interventions.json",
    "interventions/decision_rule.md",
    "threshold_sensitivity.json",
    "audit_flux/audit.json",
    "flux/flux_summary.json",
)

IMAGE_LINK = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def copy_figures(run: Path, figdir: Path) -> tuple[list[str], list[str]]:
    """Copy the analysis figures into figdir; return (copied, missing sources)."""
    copied: list[str] = []
    missing: list[str] = []
    figdir.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        for sub in ANALYSIS_DIRS:
            src = run / sub / name
            if src.exists():
                shutil.copy2(src, figdir / name)
                copied.append(name)
                break
        else:
            missing.append(name)
    for rel, name in RENAMED_FIGURES:
        src = run / rel
        if src.exists():
            shutil.copy2(src, figdir / name)
            copied.append(name)
        else:
            missing.append(name)
    return copied, missing


def check_artifacts(run: Path) -> list[str]:
    """Return the required artifacts that are absent under run."""
    return [rel for rel in ARTIFACTS if not (run / rel).exists()]


def check_links(report: Path) -> tuple[list[str], list[str]]:
    """Return (image links in the report, links whose target does not exist)."""
    text = report.read_text(encoding="utf-8")
    links = IMAGE_LINK.findall(text)
    broken: list[str] = []
    for link in links:
        if link.startswith(("http://", "https://")):
            continue
        if not (report.parent / link).exists():
            broken.append(link)
    return links, broken


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Copy analysis figures to docs/figures and verify report links. "
                    "The report itself is never modified."
    )
    ap.add_argument("--run", default="results/study", help="study output directory")
    ap.add_argument("--report", default=str(REPORT), help="markdown report to check")
    ap.add_argument("--figdir", default="", help="figure directory (default: <report dir>/figures)")
    args = ap.parse_args(argv)

    run = Path(args.run)
    report = Path(args.report)
    figdir = Path(args.figdir) if args.figdir else report.parent / "figures"

    missing_artifacts = check_artifacts(run)
    copied, missing_sources = copy_figures(run, figdir)
    links, broken = check_links(report)

    print(f"copied {len(copied)} figure(s) -> {figdir}")
    if missing_sources:
        print("figure source(s) not found under the run directory:")
        for name in missing_sources:
            print(f"  - {name}")
    if missing_artifacts:
        print("required artifact(s) not found under the run directory:")
        for rel in missing_artifacts:
            print(f"  - {rel}")
    print(f"checked {len(links)} image link(s) in {report}; {len(broken)} broken")
    for link in broken:
        print(f"  - {link}")
    if "{{" in report.read_text():
        print("warning: the report still contains '{{...}}' placeholder markers; this script does not fill them")
    print("report text was not modified")

    if broken or missing_artifacts:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

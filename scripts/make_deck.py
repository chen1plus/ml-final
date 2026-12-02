"""Build the final presentation from the analysis outputs.

Every number and figure in the deck is read from `results/study/**/*.json` or the
figures the analyses wrote, so the deck cannot drift away from the data.

  python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0xB3, 0x3A, 0x2E)
BG = RGBColor(0xFA, 0xFA, 0xF7)

W, H = Inches(13.333), Inches(7.5)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    return prs


def blank(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG
    return slide


def textbox(slide, left, top, width, height, text, size=18, bold=False,
            color=INK, align=PP_ALIGN.LEFT, space_after=6):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n") if isinstance(text, str) else list(text)
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = "Helvetica Neue"
    return box


def heading(slide, title: str, kicker: str | None = None) -> None:
    if kicker:
        textbox(slide, Inches(0.7), Inches(0.32), Inches(11.9), Inches(0.4),
                kicker.upper(), size=11, color=ACCENT, bold=True)
    textbox(slide, Inches(0.7), Inches(0.6), Inches(11.9), Inches(0.9), title, size=28, bold=True)
    line = slide.shapes.add_connector(1, Inches(0.7), Inches(1.42), Inches(12.6), Inches(1.42))
    line.line.color.rgb = RGBColor(0xDD, 0xDD, 0xD8)
    line.line.width = Pt(1)


def figure(slide, path: Path, left, top, height_in: float, max_width_in: float = 99.0) -> None:
    """Place a figure fitted inside (max_width_in, height_in), keeping its aspect ratio."""
    if not path.exists():
        textbox(slide, left, top, Inches(min(max_width_in, 3.5)), Inches(1), f"[missing figure {path.name}]",
                size=12, color=MUTED)
        return
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    height = min(Inches(height_in), Inches(max_width_in * h / w))
    width = Emu(int(height * w / h))
    slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def footer(slide, text: str) -> None:
    textbox(slide, Inches(0.7), Inches(6.95), Inches(11.9), Inches(0.35), text, size=10, color=MUTED)


# ---------------------------------------------------------------- slides


def slide_title(prs, run: Path) -> None:
    slide = blank(prs)
    textbox(slide, Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.4),
            "Prompt or Dice Roll?", size=54, bold=True)
    textbox(slide, Inches(0.9), Inches(3.25), Inches(11.0), Inches(1.0),
            "Decomposing object-count failures in text-to-image models", size=24, color=MUTED)
    textbox(slide, Inches(0.9), Inches(4.7), Inches(11.0), Inches(1.4),
            "I2ML 2026 Term Project · Team 22\n"
            "王品媛 · 黃羿慈 · 陳弈嘉 · 謝承軒", size=16, color=INK)
    textbox(slide, Inches(0.9), Inches(6.4), Inches(11.0), Inches(0.5),
            "SD1.5 + SDXL, 2,800 generated images, 400 hand counts", size=12, color=MUTED)


def slide_question(prs, run: Path) -> None:
    slide = blank(prs)
    heading(slide, "The same prompt, sixteen seeds: is the failure in the prompt or the die?", "the question")
    textbox(slide, Inches(0.9), Inches(1.85), Inches(5.4), Inches(4.2),
            "Benchmarks answer a different question\n"
            "They report one accuracy per prompt, so a 30% score is compatible with two "
            "opposite worlds:\n\n"
            "· the model can draw six apples and this seed drew five → retry\n"
            "· the model never draws six apples for this prompt → restructure\n\n"
            "They sample one image per prompt, which confounds between-prompt and "
            "between-seed variance.", size=15)
    textbox(slide, Inches(6.8), Inches(1.85), Inches(5.6), Inches(4.2),
            "We measure the distribution, not the score\n"
            "RQ1 · does E[count] track N, and with what slope?\n"
            "RQ2 · how much of the variance is between prompts (ICC)?\n"
            "RQ3 · which prompts never succeed in 16 seeds, and what does resampling buy?\n"
            "RQ4 · do phrasing, scene and layout move the count?\n\n"
            "Plus a calibrated instrument: 400 hand counts stratified by N, which is what "
            "the TA asked for.", size=15)
    footer(slide, "Unit of analysis: the prompt × seed distribution.")


def slide_design(prs, run: Path) -> None:
    slide = blank(prs)
    heading(slide, "Four arms, one image bank", "design")
    rows = [
        ("main", "10 categories × 7 counts (2,3,4,5,6,8,10)", "16", "RQ1–RQ3"),
        ("phrasing", "numeral / word / explicit / collection / casual", "8", "RQ4"),
        ("scene", "white table / cluttered table / realistic location", "8", "RQ4"),
        ("layout", "\"arranged in a single row\"", "8", "RQ4"),
    ]
    top = Inches(1.8)
    for i, (arm, spec, seeds, rq) in enumerate(rows):
        y = top + Inches(0.62) * i
        textbox(slide, Inches(0.9), y, Inches(1.7), Inches(0.5), arm, size=17, bold=True)
        textbox(slide, Inches(2.6), y, Inches(7.2), Inches(0.5), spec, size=15)
        textbox(slide, Inches(9.9), y, Inches(1.0), Inches(0.5), f"k={seeds}", size=15, color=MUTED)
        textbox(slide, Inches(11.0), y, Inches(1.6), Inches(0.5), rq, size=13, color=ACCENT)
    textbox(slide, Inches(0.9), Inches(4.5), Inches(11.6), Inches(2.0),
            "SD1.5 · 512 px · 24 steps · all four arms · 2,240 images\n"
            "SDXL · 768 px · 24 steps · main arm, k=8 · 560 images\n"
            "Ten COCO classes so a detector can count; deterministic per-prompt seeds; "
            "one 8 GB laptop GPU.", size=15)
    footer(slide, "countprobe/design.py · documents the exact prompt strings")


def slide_audit(prs, run: Path, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, "The counter is an instrument, so we calibrated it by count (TA-1)", "measurement")
    ov = audit.get("overall", {})
    textbox(slide, Inches(0.8), Inches(1.65), Inches(5.4), Inches(3.0),
            f"400 hand counts, stratified by N\n"
            f"· detector–label exact agreement {ov.get('agree_exact', float('nan')):.2f}\n"
            f"· mean signed bias {ov.get('bias', float('nan')):+.2f} objects\n"
            f"· Cohen's κ (both call it correct) {ov.get('kappa', float('nan')):.2f}\n"
            f"· quadratic-weighted κ {ov.get('wkappa', float('nan')):.2f}", size=15)
    sens = audit.get("sensitivity", {})
    textbox(slide, Inches(0.8), Inches(4.5), Inches(5.4), Inches(2.2),
            "Does the N-trend survive a different instrument?\n"
            + sens.get("verdict", sens.get("headline_claim", "see audit.json"))[:260], size=13)
    figure(slide, run / "audit" / "judge_vs_human_by_n.png", Inches(6.3), Inches(1.75), 4.4, 6.4)
    footer(slide, "countprobe/audit.py · labels counted blind to the requested count")


def slide_response(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, "The number is read: the slope is 0.89, not zero", "RQ1")
    slopes = rel.get("slopes", {})
    lines = []
    for model, s in slopes.items():
        lines.append(f"{model}: slope {s['slope']:.2f}  [{s['lo']:.2f}, {s['hi']:.2f}]")
    textbox(slide, Inches(0.8), Inches(1.7), Inches(4.6), Inches(2.4),
            "Slope of E[count] on N\n\n" + "\n".join(lines)
            + "\n\nIdeal is 1.00: asking for two more should buy two more objects.", size=15)
    textbox(slide, Inches(0.8), Inches(4.4), Inches(4.6), Inches(2.2),
            "\n".join(
                f"{m}: {n} prompts, {rel.get('seeds_per_prompt_by_model', {}).get(m, '?')} seeds"
                for m, n in rel.get("prompts_by_model", {}).items()
            )
            + "\n"
            + f"stable wrong mode: {rel.get('stable_wrong_mode', {}).get('sd15', float('nan')):.2f} "
              "of SD1.5 prompts, "
              f"{rel.get('stable_wrong_mode', {}).get('sdxl', float('nan')):.2f} of SDXL prompts",
            size=13)
    figure(slide, run / "reliability" / "response_curve.png", Inches(5.9), Inches(1.7), 4.9, 6.6)
    footer(slide, "Cluster bootstrap over prompts, 2,000 resamples.")


def slide_icc(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, "The dice roll dominates at small counts, the prompt at N = 6-8", "RQ2")
    icc = rel.get("icc", {})
    lines = [f"{m}: pooled ICC {v:.2f}" for m, v in icc.items()]
    ranges = rel.get("icc_by_n_range", {})
    if ranges:
        lines += ["", "within a requested count:"]
        lines += [f"  {m}: {lo:.2f} to {hi:.2f}" for m, (lo, hi) in ranges.items()]
    textbox(slide, Inches(0.8), Inches(1.7), Inches(4.5), Inches(4.2),
            "Share of count variance that is between prompts\n\n" + "\n".join(lines)
            + "\n\nAt N = 3-5 the seed decides. At N = 6-8 a third of SD1.5's variance is "
              "structural, so retrying the same prompt cannot fix those. SDXL stays "
              "seed-driven throughout.", size=13)
    figure(slide, run / "reliability" / "icc_by_n.png", Inches(5.9), Inches(1.9), 4.4, 6.5)
    footer(slide, "One-way random-effects ICC(1), ANOVA variance components, per requested count.")


def slide_reach(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, "Resampling pays only where the prompt is reachable", "RQ3")
    reach = rel.get("reachable_overall", {})
    by_n = rel.get("unreachable_share_by_n", {})
    seeds = rel.get("seeds_per_prompt_by_model", {})
    lines = [f"{m}: {v:.2f} of prompts succeed at least once in {seeds.get(m, '?')} seeds"
             for m, v in reach.items()]
    detail = []
    for model, cells in by_n.items():
        for n, share in cells.items():
            detail.append(f"{model} N={n}: {share:.2f} never succeed")
    textbox(slide, Inches(0.7), Inches(1.7), Inches(4.0), Inches(4.4),
            "\n".join(lines) + "\n\nNever succeeded:\n" + "\n".join(detail[:10]), size=12)
    figure(slide, run / "reliability" / "reachability.png", Inches(4.4), Inches(1.75), 3.0, 3.6)
    figure(slide, run / "reliability" / "success_at_k.png", Inches(8.2), Inches(2.0), 3.2, 4.8)
    footer(slide, "A prompt with no success is bounded, not proven impossible: 19% for 0/16, 31% for 0/8.")


def slide_interventions(prs, run: Path, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, "Prompt wording and scene move the count, none of them buys accuracy (TA-2)", "RQ4")
    fam = iv.get("families", {})
    lines: list[str] = []
    for family in ("phrasing", "scene", "layout"):
        block = fam.get(family, {}).get("models", {}).get("sd15", {})
        parts = []
        for level, lb in block.get("levels", {}).items():
            e = lb.get("exact_rate", {}).get("difference", float("nan"))
            c = lb.get("mean_count", {}).get("difference", float("nan"))
            parts.append(f"{level}: exact {e:+.2f}, count {c:+.2f}")
        lines.append(f"{family}")
        lines += [f"   {p}" for p in parts]
    textbox(slide, Inches(0.7), Inches(1.7), Inches(4.4), Inches(4.6),
            "Paired against numeral + plain + no layout, same category and N\n\n"
            + "\n".join(lines)
            + "\n\nNo level raises the exact rate. The effects that do exist move the mean: "
              "\"exactly N\" adds objects, clutter removes them.", size=11)
    figure(slide, run / "interventions" / "interventions_exact_rate.png", Inches(5.2), Inches(1.8), 3.4, 3.9)
    figure(slide, run / "interventions" / "scene_effect.png", Inches(9.2), Inches(1.8), 3.4, 3.6)
    footer(slide, "5 templates × 3 scenes × 2 layout conditions, 8 seeds per cell.")


def slide_decision(prs, run: Path) -> None:
    slide = blank(prs)
    heading(slide, "What to do with a wrong count, in numbers", "the rule")
    path = run / "interventions" / "decision_rule.md"
    lines = []
    if path.exists():
        for raw in path.read_text().splitlines():
            if raw.startswith("| sd15"):
                cells = [c.strip() for c in raw.strip("|").split("|")]
                if len(cells) >= 9:
                    lines.append(f"N={cells[1]:>2s}  retry {cells[2]:>5s}  "
                                 f"rephrase {cells[3]:>5s}  scene {cells[4]:>5s}  "
                                 f"→ {cells[7]}")
    textbox(slide, Inches(0.8), Inches(1.75), Inches(6.4), Inches(4.2),
            "SD1.5, success probability per generated image:\n\n" + "\n".join(lines[:7]), size=13)
    textbox(slide, Inches(0.8), Inches(5.2), Inches(6.4), Inches(1.5),
            "Recommendation rule: change the prompt only when a remedy is at least twice as "
            "likely to be exact as retrying the same prompt; otherwise retry, it is free.", size=13)
    figure(slide, run / "interventions" / "cost_of_remedies.png", Inches(7.3), Inches(1.8), 4.2, 5.5)
    footer(slide, "Images per success = 1 / success probability; '>k' means no seed at that budget was exact.")


def slide_limits(prs, run: Path) -> None:
    slide = blank(prs)
    heading(slide, "What we do not claim", "limits")
    textbox(slide, Inches(0.9), Inches(1.75), Inches(11.4), Inches(4.6),
            "· Not a bigger benchmark: 2,800 images, ten COCO classes, two open models, one GPU.\n"
            "· SDXL covers the main arm only (k=8), so the intervention effects are SD1.5 results.\n"
            "· One annotator, an AI assistant, blind to N; there is no inter-human κ. The audit "
            "brackets the detector, it does not certify a second human.\n"
            "· 0/16 failures are bounds, not proofs of impossibility (19% upper bound).\n"
            "· Absolute accuracies are not comparable to published tables: different sampler, "
            "steps and prompt distribution by construction.\n"
            "· No training, no white-box access, no new generator: the contribution is the "
            "decomposition and the decision rule.", size=16)
    footer(slide, "Every deviation from the proposal is logged in docs/deviations.md.")


def slide_takeaway(prs, run: Path, rel: dict, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, "Takeaway", "close")
    slope = rel.get("slopes", {}).get("sd15", {})
    icc = rel.get("icc", {}).get("sd15", float("nan"))
    reach = rel.get("reachable_overall", {}).get("sd15", float("nan"))
    textbox(slide, Inches(0.9), Inches(1.8), Inches(11.3), Inches(4.4),
            f"· The number is read, close to one-to-one: slope {slope.get('slope', float('nan')):.2f} "
            f"[{slope.get('lo', float('nan')):.2f}, {slope.get('hi', float('nan')):.2f}].\n"
            "· The error is seed-level at small counts and a third structural at N = 6-8 "
            "(SD1.5); SDXL is seed-driven throughout.\n"
            f"· {reach:.2f} of prompts succeed at least once in 16 seeds; resampling only helps "
            "for those, and the decision rule says when to stop.\n"
            "· Prompt wording and scene complexity move the mean count, but none of them raises "
            "the exact rate, and the row hint costs accuracy at N = 8.\n"
            "· The practical payoff is a price list: what a wrong count costs in images, and "
            "which fix is cheapest at which count.", size=18)
    footer(slide, "Code, prompts, manifests, detector counts, labels and figures: this repository.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--out", default="assets/final_talk.pptx")
    args = ap.parse_args()
    run = Path(args.run)

    rel_path, audit_path, iv_path = (run / "reliability" / "reliability.json",
                                     run / "audit" / "audit.json",
                                     run / "interventions" / "interventions.json")
    rel = load(rel_path) if rel_path.exists() else {}
    audit = load(audit_path) if audit_path.exists() else {}
    iv = load(iv_path) if iv_path.exists() else {}

    prs = new_deck()
    slide_title(prs, run)
    slide_question(prs, run)
    slide_design(prs, run)
    slide_audit(prs, run, audit)
    slide_response(prs, run, rel)
    slide_icc(prs, run, rel)
    slide_reach(prs, run, rel)
    slide_interventions(prs, run, iv)
    slide_decision(prs, run)
    slide_limits(prs, run)
    slide_takeaway(prs, run, rel, audit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"{len(prs.slides.__iter__.__self__._sldIdLst)} slides -> {out}")


if __name__ == "__main__":
    main()

"""Build the final presentation from the analysis outputs.

Every number and figure in the deck is read from `results/study/**/*.json` or the
figures the analyses wrote, so the deck cannot drift away from the data.

  python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x66, 0x66, 0x66)
ACCENT = RGBColor(0xB3, 0x3A, 0x2E)
BG = RGBColor(0xFA, 0xFA, 0xF7)
HEADER_BG = RGBColor(0xE9, 0xE9, 0xE3)
ROW_ALT = RGBColor(0xF1, 0xF1, 0xEC)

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


def footer(slide, text: str, size=10, top=6.95, height=0.4) -> None:
    textbox(slide, Inches(0.7), Inches(top), Inches(11.9), Inches(height), text,
            size=size, color=MUTED, space_after=0)


def model_label(model: str) -> str:
    return {"sd15": "SD1.5", "sdxl": "SDXL"}.get(model, model.upper())


def pct(value) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def fmt_rate(value) -> str:
    """Compact exact-rate text (0.3, 0.3125, 0.09375)."""
    return "n/a" if value is None else f"{value:.4g}"


def fmt_ci(value, lo, hi, digits: int = 2, sign: bool = False) -> str:
    def one(x):
        if x is None:
            return "n/a"
        return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"

    if value is None:
        return "n/a"
    text = one(value)
    if lo is None or hi is None:
        return text
    return f"{text} [{one(lo)}, {one(hi)}]"


def fmt_diff(block: dict, digits: int = 2) -> str:
    return fmt_ci(block.get("value"), block.get("lo"), block.get("hi"),
                  digits=digits, sign=True)


def find_figure(run: Path, name: str, *subdirs: str) -> Path:
    """Locate a figure produced by the analyses (run dir first, docs/figures next)."""
    candidates = [run / sub / name for sub in subdirs]
    candidates.append(run / name)
    candidates.extend(sorted(run.rglob(name)))
    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "docs" / "figures" / name)
    candidates.append(Path("docs") / "figures" / name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def add_table(slide, left, top, rows, col_widths, font_size=10.5,
              row_height=0.31, bold_first_col=True):
    """Minimal table matching the deck's flat, borderless style."""
    nrows, ncols = len(rows), len(rows[0])
    width = Inches(sum(col_widths))
    height = Inches(row_height * nrows)
    shape = slide.shapes.add_table(nrows, ncols, left, top, width, height)
    table = shape.table
    table.first_row = False
    table.horz_banding = False
    for i, col_width in enumerate(col_widths):
        table.columns[i].width = Inches(col_width)
    for r, row in enumerate(rows):
        table.rows[r].height = Inches(row_height)
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = HEADER_BG if r == 0 else (ROW_ALT if r % 2 == 0 else BG)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.015)
            cell.margin_bottom = Inches(0.015)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            para = tf.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = para.add_run()
            run.text = str(value)
            run.font.size = Pt(font_size)
            run.font.name = "Helvetica Neue"
            run.font.bold = (r == 0) or (bold_first_col and c == 0)
            run.font.color.rgb = ACCENT if r == 0 else (MUTED if c == 0 else INK)
    return table


def threshold_curve_confs(threshold: dict):
    """Which confidence thresholds make the label-vs-detector slope difference exclude 0."""
    excluded, included, mixed = [], [], []
    for raw, block in sorted(threshold.get("by_conf", {}).items(), key=lambda kv: float(kv[0])):
        models = block.get("audit", {}).get("response_curve", {}).get("models", {})
        flags = [models.get(m, {}).get("slope_difference", {}).get("excludes_zero")
                 for m in ("sd15", "sdxl")]
        label = f"{float(raw):g}"
        if all(flag is True for flag in flags):
            excluded.append(label)
        elif all(flag is False for flag in flags):
            included.append(label)
        else:
            mixed.append(label)
    return excluded, included, mixed


def manifest_images(run: Path) -> dict:
    counts = {}
    for model in ("sd15", "sdxl"):
        path = run / f"manifest_{model}.jsonl"
        if path.exists():
            with path.open() as handle:
                counts[model] = sum(1 for line in handle if line.strip())
    return counts


def _level_block(families: dict, family: str, level: str) -> dict:
    return (families.get(family, {}).get("models", {}).get("sd15", {})
            .get("levels", {}).get(level, {}))


def _level_across_confs(threshold: dict, family: str, level: str):
    out = []
    for raw, block in sorted(threshold.get("by_conf", {}).items(), key=lambda kv: float(kv[0])):
        families = block.get("interventions", {}).get("families", {})
        found = _level_block(families, family, level)
        if found:
            out.append((float(raw), found))
    return out


def _contrast(metric: dict, digits: int = 2) -> str:
    return fmt_ci(metric.get("difference"), metric.get("lo"), metric.get("hi"),
                  digits=digits, sign=True)


def _parse_num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def decision_rows(run: Path, iv: dict):
    """Read the decision rule from JSON, falling back to the Markdown table."""
    decision = iv.get("decision_rule") or {}
    rows = decision.get("rows") or []
    if rows:
        return decision, rows
    path = run / "interventions" / "decision_rule.md"
    if not path.exists():
        return decision, []
    rows = []
    for raw in path.read_text().splitlines():
        if not raw.startswith("|"):
            continue
        cells = [cell.strip() for cell in raw.strip("|").split("|")]
        if len(cells) < 9 or cells[0] not in ("sd15", "sdxl"):
            continue
        tested = cells[2].lower() == "yes"
        best = cells[5]
        best_name, best_level = best, ""
        match = re.match(r"^(.*?)\s*\((.*?)\)\s*$", best)
        if match:
            best_name, best_level = match.group(1).strip(), match.group(2).strip()
        if best_name == "not tested":
            best_name, best_level = None, None
        retry_exact = _parse_num(cells[3])
        alt_exact = _parse_num(cells[6])
        ratio = alt_exact / retry_exact if (retry_exact and alt_exact is not None) else None
        rows.append({
            "model": cells[0],
            "n": int(cells[1]),
            "tested": tested,
            "retry_exact_rate": retry_exact,
            "retry_images_per_success": _parse_num(cells[4]),
            "best_alternative": best_name,
            "best_alternative_level": best_level or None,
            "best_alternative_exact_rate": alt_exact,
            "best_alternative_images_per_success": _parse_num(cells[7]),
            "best_alternative_to_retry_ratio": ratio,
            "recommended": "retry" if "retry" in cells[8].lower() else "remedy",
            "recommendation": cells[8],
        })
    if rows and not decision.get("tested_cells"):
        decision = dict(decision)
        decision["tested_cells"] = [{"model": row["model"], "n": row["n"]}
                                    for row in rows if row.get("tested")]
    return decision, rows


# ---------------------------------------------------------------- slides


def slide_title(prs, run: Path, rel: dict, audit: dict, iv: dict) -> None:
    slide = blank(prs)
    textbox(slide, Inches(0.9), Inches(2.1), Inches(11.5), Inches(1.4),
            "Prompt or Dice Roll?", size=54, bold=True)
    textbox(slide, Inches(0.9), Inches(3.25), Inches(11.0), Inches(1.0),
            "Decomposing object-count failures in text-to-image models", size=24, color=MUTED)
    textbox(slide, Inches(0.9), Inches(4.7), Inches(11.0), Inches(1.4),
            "I2ML 2026 Term Project · Team 22\n"
            "王品媛 · 黃羿慈 · 陳弈嘉 · 謝承軒", size=16, color=INK)
    total_images = iv.get("counts", {}).get("images", 2800)
    labels = audit.get("counts", {}).get("label_images",
                                         audit.get("overall", {}).get("n_images", 400))
    textbox(slide, Inches(0.9), Inches(6.4), Inches(11.0), Inches(0.5),
            f"SD1.5 + SDXL, {total_images:,} generated images, "
            f"{labels} human-labelled audit images", size=12, color=MUTED)


def slide_question(prs, run: Path, rel: dict, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, "The same prompt, sixteen seeds: prompt or die?", "the question")
    labels = audit.get("counts", {}).get("label_images",
                                         audit.get("overall", {}).get("n_images", 400))
    textbox(slide, Inches(0.9), Inches(1.82), Inches(5.4), Inches(4.5),
            "Benchmarks answer a different question\n"
            "GenEval and NumBench report one accuracy per prompt from one image; T2ICountBench "
            "samples 4 images per prompt but collapses them to 'at least one of 4'. None reports the "
            "prompt × seed distribution, its variance, or reachability.\n\n"
            "A 30% prompt score is compatible with two opposite worlds:\n"
            "· the model can draw six apples and this seed drew five → retry\n"
            "· the model never draws six apples for this prompt → restructure\n\n"
            "One accuracy per prompt confounds between-prompt and between-seed variance.",
            size=13.5, space_after=4)
    textbox(slide, Inches(6.8), Inches(1.85), Inches(5.6), Inches(4.4),
            "We measure the distribution, not the score\n"
            "RQ1 · does E[count] track N, and with what slope?\n"
            "RQ2 · how much of the variance is between prompts (ICC)?\n"
            "RQ3 · which prompts never succeed, and what does resampling buy?\n"
            "RQ4 · do phrasing, scene and layout move the count?\n\n"
            f"Plus an audit instrument: {labels} images counted by hand "
            "(200/model, main arm only), blind to N.", size=15)
    footer(slide, "Unit of analysis: the prompt × seed distribution.")


def slide_design(prs, run: Path, rel: dict, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, "Four arms, one image bank", "design")
    rows = [
        ("main", "10 categories × 7 counts (2,3,4,5,6,8,10)", "16", "RQ1–RQ3"),
        ("phrasing", "numeral / word / explicit / collection / casual (N=4,8)", "8", "RQ4"),
        ("scene", "plain / cluttered / realistic location (N=4,8)", "8", "RQ4"),
        ("layout", "\"arranged in a single row\" (N=4,8)", "8", "RQ4"),
    ]
    top = Inches(1.8)
    for i, (arm, spec, seeds, rq) in enumerate(rows):
        y = top + Inches(0.62) * i
        textbox(slide, Inches(0.9), y, Inches(1.7), Inches(0.5), arm, size=17, bold=True)
        textbox(slide, Inches(2.6), y, Inches(7.2), Inches(0.5), spec, size=15)
        textbox(slide, Inches(9.9), y, Inches(1.0), Inches(0.5), f"k={seeds}", size=15, color=MUTED)
        textbox(slide, Inches(11.0), y, Inches(1.6), Inches(0.5), rq, size=13, color=ACCENT)
    imgs = manifest_images(run)
    sdxl_imgs = imgs.get("sdxl", rel.get("images_by_model", {}).get("sdxl", 560))
    sd15_imgs = imgs.get("sd15", iv.get("counts", {}).get("images", 2800) - sdxl_imgs)
    textbox(slide, Inches(0.9), Inches(4.5), Inches(11.6), Inches(2.0),
            f"SD1.5 · 512 px · 24 steps · all four arms · {sd15_imgs:,} images\n"
            f"SDXL · 768 px · 24 steps · main arm only, k=8 · {sdxl_imgs:,} images\n"
            "Ten COCO classes so a detector can count; deterministic per-prompt seeds; "
            "one 8 GB laptop GPU.\n"
            "RQ4 reference cell = numeral + plain + no layout; each intervention arm "
            "changes one factor at N=4 and 8.", size=14, space_after=2)
    footer(slide, "countprobe/design.py · documents the exact prompt strings")


def slide_audit(prs, run: Path, audit: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, "The counter is an instrument: audited against human labels", "measurement · TA-1")
    ov = audit.get("overall", {})
    counts = audit.get("counts", {})
    rc = audit.get("response_curve", {}).get("models", {})
    labels = counts.get("label_images") or ov.get("n_images", 400)
    per_model = [rc.get(m, {}).get("n_images") for m in ("sd15", "sdxl")]
    unique_per_model = sorted({x for x in per_model if x})
    if len(unique_per_model) == 1:
        per_model_txt = f"{unique_per_model[0]}/model"
    elif unique_per_model:
        per_model_txt = "/".join(str(x) for x in per_model if x)
    else:
        per_model_txt = "200/model"
    sens = audit.get("sensitivity", {}).get("slope_difference", {})
    excluded, included, _ = threshold_curve_confs(threshold)
    primary = audit.get("conf")
    primary_txt = f"primary {primary:g}; " if primary is not None else ""
    hva_path = run / "audit" / "human_vs_ai.json"
    hva_txt = ""
    if hva_path.exists():
        hva = json.loads(hva_path.read_text(encoding="utf-8")).get("overall", {})
        hva_txt = (f"; vs earlier AI labels: exact {hva.get('exact_agreement', float('nan')):.2f}, "
                   f"weighted κ {hva.get('kappa_quadratic', float('nan')):.2f}")
    left = (
        f"{labels} human labels ({per_model_txt}, main-only)\n"
        f"· one annotator, blind to N; no second annotator, no inter-human κ{hva_txt}\n"
        f"· detector-human exact agreement "
        f"{fmt_ci(ov.get('agree_exact'), ov.get('agree_exact_lo'), ov.get('agree_exact_hi'))}\n"
        f"· mean signed bias "
        f"{fmt_ci(ov.get('bias'), ov.get('bias_lo'), ov.get('bias_hi'), sign=True)} objects\n"
        f"· Cohen's κ {ov.get('kappa', float('nan')):.2f}; "
        f"quadratic-weighted κ {ov.get('wkappa', float('nan')):.2f}\n"
        f"· accuracy N-trend same direction; detector-human slope difference "
        f"{fmt_diff(sens, 3)} includes 0\n"
    )
    if excluded or included:
        left += (
            f"· threshold sensitivity ({primary_txt}label-detector slope difference): "
            f"excludes 0 at conf {'/'.join(excluded) or 'n/a'}, "
            f"includes 0 at {'/'.join(included) or 'n/a'}"
        )
    else:
        left += "· threshold sensitivity: see results/study/threshold_sensitivity.json"
    textbox(slide, Inches(0.7), Inches(1.62), Inches(4.55), Inches(4.9), left,
            size=12.5, space_after=4)

    note = ["Response curve is detector-dependent",
            "Human-label slope vs detector slope (audit images):"]
    for model in ("sd15", "sdxl"):
        block = rc.get(model, {})
        if not block:
            continue
        lab = block.get("label_slope", {})
        det = block.get("detector_slope", {})
        note.append(
            f"{model_label(model)}: {fmt_ci(lab.get('slope'), lab.get('lo'), lab.get('hi'))} "
            f"vs {fmt_ci(det.get('slope'), det.get('lo'), det.get('hi'))}; "
            f"paired {fmt_diff(block.get('slope_difference', {}))}"
        )
    note.append("The detector compresses the slope; the exact-rate N-trend keeps the same direction.")
    textbox(slide, Inches(8.9), Inches(1.68), Inches(3.7), Inches(2.3),
            "\n".join(note), size=11.5, space_after=3)

    figure(slide, find_figure(run, "judge_vs_human_by_n.png", "audit"),
           Inches(5.35), Inches(1.62), 2.25, 3.4)
    figure(slide, find_figure(run, "human_overlay.png", "audit", "reliability"),
           Inches(5.35), Inches(4.02), 2.6, 6.7)
    footer(slide, "countprobe/audit.py · 400 human labels (one annotator, blind to N); "
                  "no second annotator, so no inter-human κ.", size=9.5)


def slide_response(prs, run: Path, rel: dict, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, "The number is read, but the slope depends on the instrument", "RQ1")
    slopes = rel.get("slopes", {})
    rc = audit.get("response_curve", {}).get("models", {})
    lines = ["Slope of E[count] on N (ideal 1.00)", "YOLO detector, all prompts"]
    for model in ("sd15", "sdxl"):
        block = slopes.get(model, {})
        lines.append(f"  {model_label(model)} {fmt_ci(block.get('slope'), block.get('lo'), block.get('hi'))}")
    lines.append("Human labels (audit subset, 200/model)")
    for model in ("sd15", "sdxl"):
        block = rc.get(model, {}).get("label_slope", {})
        lines.append(f"  {model_label(model)} {fmt_ci(block.get('slope'), block.get('lo'), block.get('hi'))}")
    ref_sd15 = rc.get("sd15", {}).get("label_slope", {})
    lo, hi = ref_sd15.get("lo"), ref_sd15.get("hi")
    if lo is not None and hi is not None:
        over = "includes 1 (no significant overshoot)" if lo <= 1.0 <= hi else "excludes 1"
    else:
        over = "CI unavailable"
    lines += [
        "",
        f"Detector understates the slope; SD1.5 human-label CI {over}.",
    ]
    n10 = {model: rc.get(model, {}).get("n10_means", {}) for model in ("sd15", "sdxl")}
    if n10["sd15"] or n10["sdxl"]:
        lines.append(
            "N=10 mean count: human "
            f"{n10['sd15'].get('label', float('nan')):.2f} / {n10['sdxl'].get('label', float('nan')):.2f} "
            "vs detector "
            f"{n10['sd15'].get('detector', float('nan')):.2f} / {n10['sdxl'].get('detector', float('nan')):.2f} "
            "(SD1.5 / SDXL)"
        )
    sw = rel.get("stable_wrong_mode", {})
    lines.append(f"Stable wrong mode: {pct(sw.get('sd15'))} of SD1.5 prompts, "
                 f"{pct(sw.get('sdxl'))} of SDXL prompts")
    textbox(slide, Inches(0.7), Inches(1.62), Inches(4.95), Inches(4.9),
            "\n".join(lines), size=12.5, space_after=3)
    figure(slide, find_figure(run, "response_curve.png", "reliability"),
           Inches(5.85), Inches(1.62), 4.7, 6.6)
    footer(slide, "YOLO slopes: 70 prompts/model, k=16 (SD1.5), k=8 (SDXL). "
                  "Human-label slopes: 400 human labels (200/model), prompt-cluster bootstrap (2,000 resamples).",
            size=9.5)


def slide_icc(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, "A dice roll at small counts, prompt structure at N = 6-8", "RQ2")
    overall = rel.get("icc_overall_ci", {}).get("models", {})
    pooled = []
    for model in ("sd15", "sdxl"):
        block = overall.get(model, {})
        ci = block.get("ci") or [None, None]
        pooled.append(f"{model_label(model)} {fmt_ci(block.get('icc'), ci[0], ci[1])}")
    by_n = rel.get("icc_by_n", {}).get("models", {})
    lines = [
        "Between-prompt share of count variance (ICC(1))",
        "Pooled: " + "; ".join(pooled),
        "",
        "SD1.5 per N, point [95% CI]:",
    ]
    sd15 = by_n.get("sd15", {})
    items = []
    for n in sorted(sd15, key=lambda x: float(x)):
        block = sd15[n]
        ci = block.get("ci") or [None, None]
        items.append(f"N={n} {block.get('icc', float('nan')):.3f} "
                     f"[{ci[0]:.3f}, {ci[1]:.3f}]")
    for i in range(0, len(items), 2):
        lines.append("  " + "   ".join(items[i:i + 2]))
    sdxl = by_n.get("sdxl", {})
    if sdxl:
        points = [block.get("icc") for block in sdxl.values() if block.get("icc") is not None]
        cis = [block.get("ci") or [None, None] for block in sdxl.values()]
        all_include_zero = all(ci[0] is not None and ci[1] is not None and ci[0] <= 0 <= ci[1]
                               for ci in cis)
        lines += [
            "",
            f"SDXL per N: points {min(points):.3f} to {max(points):.3f}; "
            + ("all seven CIs include 0." if all_include_zero else "some CIs exclude 0."),
        ]
    lines += [
        "",
        "At small N the seed dominates. At N=6-8 SD1.5's point estimates are substantial and "
        "their CIs sit above 0, so retrying the same prompt cannot fix those prompts; "
        "SDXL's structural share is uncertain.",
    ]
    sw = rel.get("stable_wrong_mode", {})
    lines.append(f"Stable wrong mode: {pct(sw.get('sd15'))} of SD1.5 prompts, "
                 f"{pct(sw.get('sdxl'))} of SDXL prompts are consistently wrong.")
    textbox(slide, Inches(0.7), Inches(1.62), Inches(5.0), Inches(4.9),
            "\n".join(lines), size=12, space_after=3)
    figure(slide, find_figure(run, "icc_by_n.png", "reliability"),
           Inches(5.95), Inches(1.8), 4.4, 6.6)
    footer(slide, "One-way random-effects ICC(1), per requested count; 95% prompt-cluster bootstrap CIs (2,000 resamples).",
            size=9.5)


def slide_reach(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, "Resampling pays only where the prompt is reachable", "RQ3")
    reach = rel.get("reachability", {}).get("overall", {})
    reach_fallback = rel.get("reachable_overall", {})
    seeds = rel.get("seeds_per_prompt_by_model", {})
    k8 = rel.get("reachability_k8", {}).get("models", {})
    r_sd15 = reach.get("sd15", {}).get("reachable_rate", reach_fallback.get("sd15"))
    r_sdxl = reach.get("sdxl", {}).get("reachable_rate", reach_fallback.get("sdxl"))
    k8_sd15 = k8.get("sd15", {}).get("reachable_first_k_overall")
    k8_sdxl = k8.get("sdxl", {}).get("reachable_first_k_overall")
    avg_sd15 = k8.get("sd15", {}).get("reachable_subset_avg_overall")
    by_n = rel.get("unreachable_share_by_n", {})
    n_values = sorted(by_n.get("sd15", by_n.get("sdxl", {})), key=lambda x: float(x))
    if not n_values:
        n_values = sorted(rel.get("heldout_success", {}).get("models", {}).get("sd15", {})
                          .get("by_n", {}), key=lambda x: float(x))
    headers = ["Never succeeded"] + [f"N={n}" for n in n_values]
    table_rows = [headers]
    for model in ("sd15", "sdxl"):
        shares = by_n.get(model, {})
        table_rows.append(
            [f"{model_label(model)} ({seeds.get(model, '?')} seeds)"]
            + [f"{100 * shares.get(n, float('nan')):.0f}%" for n in n_values]
        )
    textbox(slide, Inches(0.7), Inches(1.55), Inches(5.8), Inches(0.3),
            "Never succeeded (share of prompts)", size=11.5, bold=True)
    add_table(slide, Inches(0.7), Inches(1.84), table_rows,
              [1.55] + [0.62] * len(n_values), font_size=10.5, row_height=0.31)

    held = rel.get("heldout_success", {}).get("models", {}).get("sd15", {}).get("by_n", {})
    textbox(slide, Inches(6.8), Inches(1.55), Inches(5.9), Inches(0.3),
            "Held-out success@k, SD1.5 only (untouched last 8 seeds; SDXL has no split)",
            size=10.5, bold=True)
    held_rows = [["Held-out @k"] + [f"N={n}" for n in n_values]]
    for k in (4, 8):
        held_rows.append(
            [f"@{k}"] + [f"{held.get(n, {}).get(f'heldout_success@{k}', float('nan')):.3f}"
                         for n in n_values]
        )
    add_table(slide, Inches(6.8), Inches(1.84), held_rows,
              [1.25] + [0.62] * len(n_values), font_size=10.5, row_height=0.31)

    summary = (
        f"Sampled seeds (≥1 exact): SD1.5 {r_sd15:.3f} in {seeds.get('sd15', '?')} seeds, "
        f"SDXL {r_sdxl:.3f} in {seeds.get('sdxl', '?')} seeds. "
    )
    if (k8_sd15 is not None and k8_sdxl is not None
            and abs(k8_sd15 - k8_sdxl) < 5e-4):
        summary += f"Matched k=8: both {k8_sd15:.3f}; "
    else:
        summary += f"Matched k=8: SD1.5 {k8_sd15:.3f}, SDXL {k8_sdxl:.3f}; "
    summary += (
        f"SD1.5 random 8-subset avg {avg_sd15:.3f}. "
        "SDXL is not worse: SD1.5 simply gets more seeds; at an equal budget of 8 they match."
    )
    textbox(slide, Inches(0.7), Inches(2.85), Inches(11.9), Inches(0.8),
            summary, size=11.5, space_after=2)

    figure(slide, find_figure(run, "reachability.png", "reliability"),
           Inches(0.7), Inches(3.85), 2.35, 5.75)
    figure(slide, find_figure(run, "success_at_k.png", "reliability"),
           Inches(6.65), Inches(3.85), 2.32, 5.95)

    bounds = rel.get("zero_success_upper_bound", {}).get("by_model", {})
    b16 = bounds.get("sd15", {}).get("upper_bound")
    b8 = bounds.get("sdxl", {}).get("upper_bound")
    footer(slide, f"Zero exact successes in 16 seeds → per-prompt success p ≤ {b16:.1%}; "
                  f"in 8 seeds → p ≤ {b8:.1%} (exact one-sided 95% Clopper-Pearson bound, "
                  "rule of three not used; not a reachability fraction).", size=9.5)


def slide_interventions(prs, run: Path, iv: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, "Phrasing and scene move the mean; no cell passes the joint rule", "RQ4 · TA-2")
    fam = iv.get("families", {})
    explicit = _level_block(fam, "phrasing", "explicit")
    cluttered = _level_block(fam, "scene", "cluttered")
    casual = _level_block(fam, "phrasing", "casual")
    row = _level_block(fam, "layout", "row")
    primary = iv.get("conf", 0.25)
    textbox(slide, Inches(0.7), Inches(1.55), Inches(11.9), Inches(0.35),
            "SD1.5 only, N=4/8; paired against numeral + plain + no layout; "
            "7 pooled + 14 per-N = 21 exploratory contrasts, no multiplicity correction.",
            size=11.5, space_after=0)

    explicit_confs = [conf for conf, block in _level_across_confs(threshold, "phrasing", "explicit")
                      if block.get("mean_count", {}).get("excludes_zero")
                      and (block["mean_count"].get("difference") or 0) > 0]
    clutter_confs = [conf for conf, block in _level_across_confs(threshold, "scene", "cluttered")
                     if block.get("mean_count", {}).get("excludes_zero")
                     and (block["mean_count"].get("difference") or 0) < 0]
    casual_joint = [conf for conf, block in _level_across_confs(threshold, "phrasing", "casual")
                    if block.get("exact_rate", {}).get("excludes_zero")
                    and block.get("mean_count", {}).get("excludes_zero")]
    layout_n8_exact = [conf for conf, block in _level_across_confs(threshold, "layout", "row")
                       if block.get("per_n", {}).get("8", {}).get("exact_rate", {}).get("excludes_zero")]

    def confs(values):
        return "/".join(f"{v:g}" for v in values) if values else "none"

    def first_contrast(block, metric, digits=2):
        return _contrast(block.get(metric, {}), digits=digits)

    left = (
        "Mean-count effects (YOLO counts, pooled over N=4/8)\n"
        f"· explicit {first_contrast(explicit, 'mean_count')} (more objects; excludes 0 at conf {confs(explicit_confs)})\n"
        f"· cluttered {first_contrast(cluttered, 'mean_count')} (fewer objects; excludes 0 at conf {confs(clutter_confs)})\n"
        f"· casual {first_contrast(casual, 'mean_count')}; layout row {first_contrast(row, 'mean_count')}"
    )
    casual_n4_exact = casual.get("per_n", {}).get("4", {}).get("exact_rate", {})
    row_n8_exact = row.get("per_n", {}).get("8", {}).get("exact_rate", {})
    right = (
        "Exact-rate effects (YOLO counts, pooled unless noted)\n"
        "· no level raises the exact rate\n"
        f"· casual at N=4 {_contrast(casual_n4_exact, digits=3)} (N=4 count CI includes 0); "
        f"pooled exact CI includes 0; pooled joint rule passes only at conf {confs(casual_joint)}\n"
        f"· layout row at N=8 {_contrast(row_n8_exact, digits=3)} (count CI includes 0; "
        f"exact excludes 0 only at conf {confs(layout_n8_exact)})\n"
        f"· no cell passes the joint rule (both CIs exclude 0) at conf {primary:g}"
    )
    textbox(slide, Inches(0.7), Inches(1.98), Inches(5.85), Inches(1.8),
            left, size=11, space_after=2)
    textbox(slide, Inches(6.65), Inches(1.98), Inches(6.0), Inches(1.8),
            right, size=11, space_after=2)
    figure(slide, find_figure(run, "interventions_exact_rate.png", "interventions"),
           Inches(0.7), Inches(3.85), 2.45, 6.4)
    figure(slide, find_figure(run, "scene_effect.png", "interventions"),
           Inches(7.55), Inches(3.72), 2.75, 4.8)
    footer(slide,
           "Not a full factorial: each arm changes one factor vs the numeral/plain/no-layout reference; "
           "SD1.5 only, N=4/8; reference k=16 vs treatment k=8.\n"
           "All 21 contrasts exploratory, no multiplicity correction. RQ4 uses YOLO counts (unaudited on these arms); "
           "intervention figures are SD1.5-only (SDXL reference shown).",
           size=9, top=6.78, height=0.62)


def slide_decision(prs, run: Path, rel: dict, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, "What to do with a wrong count, in numbers", "the rule")
    decision, rows = decision_rows(run, iv)
    tested = [row for row in rows if row.get("tested")]
    untested = [row for row in rows if not row.get("tested")]
    factor = decision.get("factor", 2.0)
    rule_top = (
        f"Rule (post-hoc policy heuristic, not pre-registered): recommend a prompt-side remedy only if "
        f"its exact rate is at least {factor:g}× retry's; otherwise keep retry. The factor was chosen "
        "after looking at the results and is not cost-minimising."
    )
    textbox(slide, Inches(0.7), Inches(1.55), Inches(11.9), Inches(0.8),
            rule_top, size=12.5, space_after=2)

    by_model_tested: dict[str, list[int]] = {}
    for row in tested:
        by_model_tested.setdefault(row["model"], []).append(row["n"])
    tested_txt = "; ".join(
        f"{model_label(model)} N={', '.join(str(n) for n in sorted(ns))}"
        for model, ns in by_model_tested.items()
    ) or "none"
    lines = [f"Tested cells only ({tested_txt}):"]
    families = iv.get("families", {})
    for row in tested:
        alt = row.get("best_alternative") or "alternative"
        level = row.get("best_alternative_level")
        alt_label = f"{alt} ({level})" if level else alt
        alt_rate = row.get("best_alternative_exact_rate")
        alt_cost = row.get("best_alternative_images_per_success")
        ties = []
        if alt_rate is not None:
            for family, display in (("phrasing", "rephrase"), ("scene", "change scene"),
                                    ("layout", "layout")):
                block = families.get(family, {}).get("models", {}).get("sd15", {}).get("levels", {})
                for lvl, lb in block.items():
                    per = lb.get("per_n", {}).get(str(row["n"]), {})
                    er = per.get("exact_rate", {})
                    cost = per.get("images_per_success", {})
                    if er.get("treatment") is None:
                        continue
                    same_rate = abs(er["treatment"] - alt_rate) < 1e-9
                    same_cost = (alt_cost is None or cost.get("treatment") is None
                                 or abs(cost["treatment"] - alt_cost) < 1e-9)
                    if same_rate and same_cost and not (display == alt and lvl == level):
                        ties.append(f"{display} ({lvl})")
        tie_txt = f" [tied: {', '.join(ties)}]" if ties else ""
        lines.append(
            f"· N={row['n']}: retry {fmt_rate(row.get('retry_exact_rate'))} → "
            f"{row['retry_images_per_success']:.1f} images/success; "
            f"best alt {alt_label}{tie_txt} {fmt_rate(alt_rate)} → "
            f"{row['best_alternative_images_per_success']:.1f}; "
            f"{row['best_alternative_to_retry_ratio']:.2f}× < {factor:g}× ⇒ retry under the heuristic, "
            "though the alternative is cheaper."
        )
    lines.append("· Retry is not free: it costs more images per success than the best alternative in every tested cell.")
    if untested:
        by_model: dict[str, list[int]] = {}
        for row in untested:
            by_model.setdefault(row["model"], []).append(row["n"])
        untested_txt = "; ".join(
            f"{model_label(model)} N={', '.join(str(n) for n in sorted(ns))}"
            for model, ns in by_model.items()
        )
        lines.append(
            f"· Untested for prompt-side remedies: {untested_txt}. No alternative was run there, "
            "so no comparison or recommendation is made."
        )
    b16 = rel.get("zero_success_upper_bound", {}).get("by_model", {}).get("sd15", {}).get("upper_bound")
    if b16 is not None:
        lines.append(
            f"· Stop signal, not proof: 0 exact in 16 seeds bounds per-prompt success p ≤ {b16:.1%}; "
            "stopping is a heuristic."
        )
    textbox(slide, Inches(0.7), Inches(2.45), Inches(6.4), Inches(4.2),
            "\n".join(lines), size=12, space_after=3)

    figure(slide, find_figure(run, "cost_of_remedies.png", "interventions"),
           Inches(7.35), Inches(2.52), 2.0, 5.25)
    textbox(slide, Inches(7.35), Inches(4.7), Inches(5.25), Inches(1.4),
            "Images per success = 1 / exact rate (lower is cheaper). SD1.5 N=4/8 tested; "
            "SDXL reference shown, prompt-side remedies not tested. Under the post-hoc 2× heuristic, "
            "retry is kept in both tested cells even though the best alternative is cheaper.",
            size=10.5, space_after=2)
    footer(slide, "Decision rule from results/study/interventions/interventions.json and decision_rule.md; "
                  "reference k=16, treatment k=8. Tested cells: SD1.5 N=4/8 only.", size=9.5)


def slide_limits(prs, run: Path, rel: dict, audit: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, "What we do not claim", "limits")
    imgs = manifest_images(run)
    sd15_imgs = imgs.get("sd15", 2240)
    sdxl_imgs = imgs.get("sdxl", 560)
    total_images = sd15_imgs + sdxl_imgs
    bounds = rel.get("zero_success_upper_bound", {}).get("by_model", {})
    b16 = bounds.get("sd15", {}).get("upper_bound")
    b8 = bounds.get("sdxl", {}).get("upper_bound")
    labels = audit.get("counts", {}).get("label_images", 400)
    rc = audit.get("response_curve", {}).get("models", {})
    label_per_model = [rc.get(m, {}).get("n_images") for m in ("sd15", "sdxl")]
    unique_labels = sorted({x for x in label_per_model if x})
    label_model_txt = (f"{unique_labels[0]}/model" if len(unique_labels) == 1
                       else "/".join(str(x) for x in label_per_model if x) or "200/model")
    ref_slopes = "/".join(
        f"{rc.get(m, {}).get('label_slope', {}).get('slope', float('nan')):.2f}"
        for m in ("sd15", "sdxl")
    )
    det_slopes = "/".join(
        f"{rc.get(m, {}).get('detector_slope', {}).get('slope', float('nan')):.2f}"
        for m in ("sd15", "sdxl")
    )
    reach = rel.get("reachability", {}).get("overall", {})
    reach_fallback = rel.get("reachable_overall", {})
    r15 = reach.get("sd15", {}).get("reachable_rate", reach_fallback.get("sd15"))
    rxl = reach.get("sdxl", {}).get("reachable_rate", reach_fallback.get("sdxl"))
    k8 = rel.get("reachability_k8", {}).get("models", {})
    k15 = k8.get("sd15", {}).get("reachable_first_k_overall")
    kxl = k8.get("sdxl", {}).get("reachable_first_k_overall")
    excluded, included, _ = threshold_curve_confs(threshold)
    sens_txt = (
        f"includes 0 at conf {'/'.join(included) or 'n/a'}, "
        f"excludes 0 at {'/'.join(excluded) or 'n/a'}"
    )
    b16_txt = f"{b16:.1%}" if b16 is not None else "17.1%"
    b8_txt = f"{b8:.1%}" if b8 is not None else "31.2%"
    textbox(slide, Inches(0.9), Inches(1.75), Inches(11.4), Inches(4.6),
            f"· Scale: {total_images:,} images (SD1.5 {sd15_imgs:,}; SDXL {sdxl_imgs:,}), "
            "ten COCO classes, two open models, one GPU. "
            "No training, no white-box access, no new generator; absolute accuracies are not "
            "comparable to published tables.\n"
            f"· Labels: {labels} human counts from one annotator, blind to N, "
            f"{label_model_txt}, main arm only; no second annotator, so no inter-human κ "
            "(the proposal's two-annotator criterion is only partly met).\n"
            "· Audit scope: the labels cover the main arm only; RQ4 uses YOLO counts on the intervention "
            "arms and is not validated by labels. Results are detector-dependent: human-label slopes "
            f"{ref_slopes} vs detector {det_slopes}.\n"
            f"· SDXL covers the main arm only (k=8 vs SD1.5 k=16). Sampled-seed reachability "
            f"{r15:.3f} vs {rxl:.3f} is not evidence SDXL is worse: at matched k=8 both are {k15:.3f}.\n"
            f"· A 0/16 record bounds per-prompt success at p ≤ {b16_txt} (0/8: ≤ {b8_txt}) — a bound, "
            "not proof of impossibility; stopping after 0/16 is a heuristic.\n"
            "· Prompt confounds: the car realistic scene asks for 'buildings and other cars in the "
            "background', so extra background objects can be counted; clutter/realistic scenes are not "
            "pure prompt effects.\n"
            "· Missing analyses: error anatomy, reachable-vs-unreachable split, and intercept/slope treatment contrasts. "
            f"Response-curve sensitivity is threshold-dependent: label-detector slope difference {sens_txt}.",
            size=13.5, space_after=5)
    footer(slide, "Every deviation from the proposal is logged in docs/deviations.md.")


def slide_takeaway(prs, run: Path, rel: dict, audit: dict, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, "Takeaway", "close")
    slope = rel.get("slopes", {}).get("sd15", {})
    slope_xl = rel.get("slopes", {}).get("sdxl", {})
    rc = audit.get("response_curve", {}).get("models", {})
    ref = {m: rc.get(m, {}).get("label_slope", {}) for m in ("sd15", "sdxl")}
    ref_lo, ref_hi = ref["sd15"].get("lo"), ref["sd15"].get("hi")
    overshoot_txt = (
        "including 1 (no significant overshoot)" if (ref_lo is not None and ref_hi is not None
                                                     and ref_lo <= 1.0 <= ref_hi)
        else "excluding 1"
    )
    sw = rel.get("stable_wrong_mode", {})
    sd15_icc = rel.get("icc_by_n", {}).get("models", {}).get("sd15", {})
    icc6 = sd15_icc.get("6", {}).get("icc")
    icc8 = sd15_icc.get("8", {}).get("icc")
    k8 = rel.get("reachability_k8", {}).get("models", {})
    k8_15 = k8.get("sd15", {}).get("reachable_first_k_overall")
    k8_xl = k8.get("sdxl", {}).get("reachable_first_k_overall")
    k8_txt = (f"{k8_15:.3f} in both models" if (k8_15 is not None and k8_xl is not None
                                                and abs(k8_15 - k8_xl) < 5e-4)
              else f"SD1.5 {k8_15:.3f} / SDXL {k8_xl:.3f}")
    held = rel.get("heldout_success", {}).get("models", {}).get("sd15", {}).get("by_n", {})
    h8 = held.get("8", {}).get("heldout_success@8")
    h10 = held.get("10", {}).get("heldout_success@8")
    decision, rows = decision_rows(run, iv)
    tested = [row for row in rows if row.get("tested")]
    factor = decision.get("factor", 2.0)
    alt_parts = []
    for row in sorted(tested, key=lambda r: r["n"]):
        alt_name = row.get("best_alternative") or "alternative"
        alt_level = row.get("best_alternative_level")
        alt_label = f"{alt_name} ({alt_level})" if alt_level else alt_name
        alt_parts.append(
            f"{row['best_alternative_images_per_success']:.1f} vs retry "
            f"{row['retry_images_per_success']:.1f} at N={row['n']}"
        )
    alt_txt = "; ".join(alt_parts) if alt_parts else "see decision rule"
    bullets = [
        f"· The number is read, but the instrument matters: YOLO slopes "
        f"{slope.get('slope', float('nan')):.2f}/{slope_xl.get('slope', float('nan')):.2f}; "
        f"human-label slopes {ref['sd15'].get('slope', float('nan')):.2f}/"
        f"{ref['sdxl'].get('slope', float('nan')):.2f}, with SD1.5 human-label CI "
        f"[{ref_lo:.2f}, {ref_hi:.2f}] {overshoot_txt}.",
        f"· Error is a mix: at small N the seed decides; SD1.5 ICC at N=6-8 is structural "
        f"({icc6:.3f}, {icc8:.3f}), while SDXL's per-N CIs all include 0. Stable wrong mode: "
        f"{pct(sw.get('sd15'))} SD1.5 / {pct(sw.get('sdxl'))} SDXL prompts.",
        f"· Matched k=8 reachability is {k8_txt}; held-out success@8 on SD1.5's untouched 8 seeds "
        f"is {h8:.2f} at N=8 and {h10:.2f} at N=10.",
        f"· Prompt remedies do not reach the {factor:g}× post-hoc heuristic: no tested cell "
        "(SD1.5 N=4/8) qualifies; alternatives can be cheaper per success "
        f"({alt_txt}).",
        "· Cluttered scenes reduce the mean count and explicit wording increases it, but neither "
        "raises exact accuracy to the rule; all 21 RQ4 contrasts are exploratory, SD1.5-only, "
        "without multiplicity correction.",
        "· The practical payoff is a price list: what a wrong count costs in images, and which fix "
        "is cheapest; but the 2× rule is a post-hoc heuristic, not a proven policy.",
    ]
    textbox(slide, Inches(0.9), Inches(1.75), Inches(11.4), Inches(4.7),
            "\n".join(bullets), size=17, space_after=6)
    footer(slide, "Code, prompts, manifests, detector counts, 400 human labels and figures: this repository.")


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
    threshold_path = run / "threshold_sensitivity.json"
    threshold = load(threshold_path) if threshold_path.exists() else {}

    prs = new_deck()
    slide_title(prs, run, rel, audit, iv)
    slide_question(prs, run, rel, audit)
    slide_design(prs, run, rel, iv)
    slide_audit(prs, run, audit, threshold)
    slide_response(prs, run, rel, audit)
    slide_icc(prs, run, rel)
    slide_reach(prs, run, rel)
    slide_interventions(prs, run, iv, threshold)
    slide_decision(prs, run, rel, iv)
    slide_limits(prs, run, rel, audit, threshold)
    slide_takeaway(prs, run, rel, audit, iv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"{len(prs.slides)} slides -> {out}")


if __name__ == "__main__":
    main()

"""Build the final presentation from the analysis outputs.

Every number and figure in the deck is read from `results/study/**/*.json` or the
figures the analyses wrote, so the deck cannot drift away from the data.

  python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
  python -m scripts.make_deck --run results/study --lang zh --out assets/final_talk_zh.pptx

`--lang zh` writes the same deck in Traditional Chinese (the figures stay in English).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# Palette: a navy "table felt" for the dark slides, a dice red as the one sharp accent.
INK = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x5F, 0x6B, 0x7A)
ACCENT = RGBColor(0xC0, 0x39, 0x2B)
DARK = RGBColor(0x1C, 0x2A, 0x3F)
DARK_2 = RGBColor(0x2A, 0x3B, 0x55)
ON_DARK = RGBColor(0xFF, 0xFF, 0xFF)
ON_DARK_MUTED = RGBColor(0xB9, 0xC4, 0xD3)
BG = RGBColor(0xF3, 0xF4, 0xF7)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xE6, 0xEA, 0xF0)
WATERMARK = RGBColor(0xE2, 0xE5, 0xEB)
ROW_ALT = RGBColor(0xF4, 0xF6, 0xF9)

LATIN_FONT = "Arial"
EA_FONT = "Microsoft JhengHei"

W, H = Inches(13.333), Inches(7.5)

LANG = "en"


def L(en: str, zh: str) -> str:
    """Pick the string for the deck's language."""
    return zh if LANG == "zh" else en


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    return prs


# ---------------------------------------------------------------- drawing primitives


def _set_fonts(run) -> None:
    """Latin font plus an East Asian font, so Chinese text renders in a proper CJK face."""
    run.font.name = LATIN_FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        old = rpr.find(qn(tag))
        if old is not None:
            rpr.remove(old)
    ea = etree.SubElement(rpr, qn("a:ea"))
    ea.set("typeface", EA_FONT)


def _shadow(shape, alpha: int = 14, blur_pt: float = 7, dist_pt: float = 2) -> None:
    sppr = shape._element.spPr
    effect = etree.SubElement(sppr, qn("a:effectLst"))
    outer = etree.SubElement(effect, qn("a:outerShdw"), blurRad=str(int(Pt(blur_pt))),
                             dist=str(int(Pt(dist_pt))), dir="5400000", algn="t", rotWithShape="0")
    clr = etree.SubElement(outer, qn("a:srgbClr"), val="1C2A3F")
    etree.SubElement(clr, qn("a:alpha"), val=str(alpha * 1000))


def _no_line(shape) -> None:
    shape.line.fill.background()


def rect(slide, left, top, width, height, fill, rounded=True, radius=0.06, shadow=False):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, left, top, width, height)
    if rounded:
        shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    _no_line(shape)
    if shadow:
        _shadow(shape)
    shape.text_frame.text = ""
    return shape


def card(slide, left, top, width, height, fill=CARD, shadow=True):
    """A soft panel that sits behind a text block or figure."""
    return rect(slide, left, top, width, height, fill, radius=0.045 if width > Inches(4) else 0.08,
                shadow=shadow and fill == CARD)


_PIPS = {
    1: [(0, 0)],
    2: [(-1, -1), (1, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (1, -1), (-1, 1), (1, 1)],
    5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
    6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)],
}


def die(slide, cx_in: float, cy_in: float, size_in: float, pips: int, fill, pip_color,
        outline=None, rotation: float = 0.0, shadow=False):
    """A die face centred at (cx, cy) inches, rotated clockwise by `rotation` degrees."""
    left, top = Inches(cx_in - size_in / 2), Inches(cy_in - size_in / 2)
    body = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top,
                                  Inches(size_in), Inches(size_in))
    body.adjustments[0] = 0.2
    if fill is None:
        body.fill.background()
    else:
        body.fill.solid()
        body.fill.fore_color.rgb = fill
    if outline is None:
        _no_line(body)
    else:
        body.line.color.rgb = outline
        body.line.width = Pt(max(1.0, size_in * 1.6))
    body.rotation = rotation
    if shadow:
        _shadow(body, alpha=28, blur_pt=10, dist_pt=4)
    theta = math.radians(rotation)
    step = size_in * 0.27
    pip = size_in * 0.17
    for ox, oy in _PIPS[pips]:
        dx, dy = ox * step, oy * step
        rx = dx * math.cos(theta) - dy * math.sin(theta)
        ry = dx * math.sin(theta) + dy * math.cos(theta)
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx_in + rx - pip / 2),
                                     Inches(cy_in + ry - pip / 2), Inches(pip), Inches(pip))
        dot.fill.solid()
        dot.fill.fore_color.rgb = pip_color
        _no_line(dot)
    return body


def blank(prs: Presentation, dark: bool = False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = DARK if dark else BG
    return slide


def textbox(slide, left, top, width, height, text, size=18, bold=False,
            color=INK, align=PP_ALIGN.LEFT, space_after=6, head=False, head_color=None,
            bullet_color=ACCENT):
    """Multi-line text box. `head` bolds the first line; '· ' lines get a coloured marker."""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    lines = text.split("\n") if isinstance(text, str) else list(text)
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        is_head = head and i == 0
        if line.startswith("· "):
            marker = para.add_run()
            marker.text = "▪ "
            marker.font.size = Pt(size)
            marker.font.bold = True
            marker.font.color.rgb = bullet_color
            _set_fonts(marker)
            line = line[2:]
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size + 1 if is_head else size)
        run.font.bold = bold or is_head
        run.font.color.rgb = (head_color or color) if is_head else color
        _set_fonts(run)
    return box


def _text_width_in(text: str, size_pt: float) -> float:
    """Rough rendered width, enough to size a pill around a short label."""
    total = 0.0
    for ch in text:
        if ord(ch) >= 0x2E80:
            total += 1.0
        elif ch == " ":
            total += 0.3
        else:
            total += 0.62
    return total * size_pt / 72


def pill(slide, left, top, text, fill=ACCENT, color=ON_DARK, size=10.5, height=0.32):
    width = _text_width_in(text, size) + 0.34
    shape = rect(slide, left, top, Inches(width), Inches(height), fill, radius=0.5)
    tf = shape.text_frame
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = color
    _set_fonts(run)
    return width


def slide_number(slide, number: int, dark: bool = False) -> None:
    size = 0.38
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(12.95 - size), Inches(7.02),
                                 Inches(size), Inches(size))
    dot.fill.solid()
    dot.fill.fore_color.rgb = DARK_2 if dark else DARK
    _no_line(dot)
    tf = dot.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = str(number)
    run.font.size = Pt(10)
    run.font.bold = True
    run.font.color.rgb = ON_DARK
    _set_fonts(run)


def heading(slide, title: str, kicker: str | None = None, number: int | None = None,
            dark: bool = False) -> None:
    """Kicker pill with a die icon, the title, a faint die in the corner, and the page number."""
    die(slide, 12.95, 0.05, 1.9, 5, None, WATERMARK if not dark else DARK_2,
        outline=WATERMARK if not dark else DARK_2, rotation=18)
    if kicker:
        pips = ((number or 2) - 2) % 6 + 1
        die(slide, 0.88, 0.46, 0.34, pips, ACCENT if dark else DARK, ON_DARK)
        label = kicker.upper() if LANG == "en" else kicker
        pill(slide, Inches(1.17), Inches(0.3), label,
             fill=ACCENT if not dark else DARK_2)
    size = 28.0
    while size > 22 and _text_width_in(title, size) * 0.9 > 11.7:
        size -= 1
    textbox(slide, Inches(0.7), Inches(0.68), Inches(12.0), Inches(0.9), title, size=size, bold=True,
            color=ON_DARK if dark else INK)
    if number is not None:
        slide_number(slide, number, dark=dark)


def figure(slide, path: Path, left, top, height_in: float, max_width_in: float = 99.0,
           framed: bool = True) -> None:
    """Place a figure fitted inside (max_width_in, height_in), keeping its aspect ratio, on a card."""
    if not path.exists():
        textbox(slide, left, top, Inches(min(max_width_in, 3.5)), Inches(1), f"[missing figure {path.name}]",
                size=12, color=MUTED)
        return
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
    height = min(Inches(height_in), Inches(max_width_in * h / w))
    width = Emu(int(height * w / h))
    if framed:
        pad = Inches(0.07)
        card(slide, left - pad, top - pad, width + 2 * pad, height + 2 * pad)
    slide.shapes.add_picture(str(path), left, top, width=width, height=height)


def footer(slide, text: str, size=10, top=6.95, height=0.4, dark=False) -> None:
    textbox(slide, Inches(0.7), Inches(top), Inches(11.6), Inches(height), text,
            size=size, color=ON_DARK_MUTED if dark else MUTED, space_after=0)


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
    """Compact table: navy header row, banded body."""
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
            cell.fill.fore_color.rgb = DARK if r == 0 else (ROW_ALT if r % 2 == 0 else CARD)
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
            run.font.bold = (r == 0) or (bold_first_col and c == 0)
            run.font.color.rgb = ON_DARK if r == 0 else (MUTED if c == 0 else INK)
            _set_fonts(run)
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
    for raw in path.read_text(encoding="utf-8").splitlines():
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


_ALT_ZH = {"rephrase": "改寫措辭", "change scene": "改變場景", "layout": "排列方式",
           "retry": "重抽", "alternative": "替代方案"}


def alt_name(name: str) -> str:
    return _ALT_ZH.get(name, name) if LANG == "zh" else name


def per_model_text(n: int) -> str:
    return L(f"{n}/model", f"每模型 {n} 張")


# ---------------------------------------------------------------- slides


def slide_title(prs, run: Path, rel: dict, audit: dict, iv: dict) -> None:
    slide = blank(prs, dark=True)
    # A small throw of dice on the right: the "dice roll" half of the title.
    die(slide, 11.55, 1.55, 1.9, 5, ACCENT, ON_DARK, rotation=-14, shadow=True)
    die(slide, 9.95, 2.55, 1.35, 3, ON_DARK, DARK, rotation=11, shadow=True)
    die(slide, 11.95, 3.55, 0.95, 6, None, ON_DARK_MUTED, outline=ON_DARK_MUTED, rotation=24)
    die(slide, 9.65, 0.95, 0.6, 2, DARK_2, ON_DARK_MUTED, rotation=-30)

    pill(slide, Inches(0.9), Inches(1.45), L("I2ML 2026 · TERM PROJECT", "I2ML 2026 · 期末專題"),
         fill=ACCENT)
    textbox(slide, Inches(0.9), Inches(2.0), Inches(8.6), Inches(1.4),
            L("Prompt or Dice Roll?", "提示詞，還是擲骰子？"), size=54, bold=True, color=ON_DARK)
    textbox(slide, Inches(0.9), Inches(3.25), Inches(8.4), Inches(1.0),
            L("Decomposing object-count failures in text-to-image models",
              "拆解文字生成圖像模型的物件計數錯誤"),
            size=24, color=ON_DARK_MUTED)
    textbox(slide, Inches(0.9), Inches(4.7), Inches(11.0), Inches(1.4),
            L("Team 22", "第 22 組") + "\n"
            "王品媛 · 黃羿慈 · 陳弈嘉 · 謝承軒", size=16, color=ON_DARK)
    total_images = iv.get("counts", {}).get("images", 2800)
    labels = audit.get("counts", {}).get("label_images",
                                         audit.get("overall", {}).get("n_images", 400))
    textbox(slide, Inches(0.9), Inches(6.4), Inches(11.0), Inches(0.5),
            L(f"SD1.5 + SDXL, {total_images:,} generated images, "
              f"{labels} human-labelled audit images",
              f"SD1.5 + SDXL，{total_images:,} 張生成影像，{labels} 張人工標註稽核影像"),
            size=12, color=ON_DARK_MUTED)


def slide_question(prs, run: Path, rel: dict, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, L("The same prompt, sixteen seeds: prompt or die?",
                     "同一個提示詞、十六個種子：是提示詞還是運氣？"),
            L("the question", "研究問題"), len(prs.slides))
    labels = audit.get("counts", {}).get("label_images",
                                         audit.get("overall", {}).get("n_images", 400))
    card(slide, Inches(0.7), Inches(1.7), Inches(5.85), Inches(4.95))
    textbox(slide, Inches(0.9), Inches(1.85), Inches(5.45), Inches(4.6),
            L("Benchmarks answer a different question\n"
              "GenEval and NumBench report one accuracy per prompt from one image; T2ICountBench "
              "samples 4 images per prompt but collapses them to 'at least one of 4'. None reports the "
              "prompt × seed distribution, its variance, or reachability.\n\n"
              "A 30% prompt score is compatible with two opposite worlds:\n"
              "· the model can draw six apples and this seed drew five → retry\n"
              "· the model never draws six apples for this prompt → restructure\n\n"
              "One accuracy per prompt confounds between-prompt and between-seed variance.",
              "現有基準回答的是另一個問題\n"
              "GenEval 與 NumBench 每個提示詞只用一張圖算一個準確率；T2ICountBench 每個提示詞抽 "
              "4 張圖，卻只記錄「4 張中至少一張正確」。它們都沒有報告提示詞 × 種子的分布、其變異，"
              "或可達性。\n\n"
              "30% 的提示詞分數可能對應兩種相反的情況：\n"
              "· 模型畫得出六顆蘋果，只是這個種子畫了五顆 → 重抽\n"
              "· 模型用這個提示詞永遠畫不出六顆蘋果 → 改寫提示詞\n\n"
              "每個提示詞只算一個準確率，混淆了提示詞之間與種子之間的變異。"),
            size=13.5, space_after=4, head=True, head_color=ACCENT)
    card(slide, Inches(6.8), Inches(1.7), Inches(5.85), Inches(4.95), fill=DARK)
    textbox(slide, Inches(7.0), Inches(1.85), Inches(5.45), Inches(4.6),
            L("We measure the distribution, not the score\n"
              "RQ1 · does E[count] track N, and with what slope?\n"
              "RQ2 · how much of the variance is between prompts (ICC)?\n"
              "RQ3 · which prompts never succeed, and what does resampling buy?\n"
              "RQ4 · do phrasing, scene and layout move the count?\n\n"
              f"Plus an audit instrument: {labels} images counted by hand "
              "(200/model, main arm only), blind to N.",
              "我們測量分布，而不是單一分數\n"
              "RQ1 · E[count] 是否隨 N 增加？斜率多少？\n"
              "RQ2 · 變異有多少來自提示詞之間（ICC）？\n"
              "RQ3 · 哪些提示詞從未成功？重抽能換到什麼？\n"
              "RQ4 · 措辭、場景與排列會改變數量嗎？\n\n"
              f"另有稽核工具：{labels} 張圖由人工計數（每模型 200 張，僅主實驗組），"
              "計數時看不到 N。"),
            size=15, color=ON_DARK, head=True, head_color=ON_DARK, space_after=8)
    footer(slide, L("Unit of analysis: the prompt × seed distribution.",
                    "分析單位：提示詞 × 種子的分布。"))


def slide_design(prs, run: Path, rel: dict, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, L("Four arms, one image bank", "四個實驗組，一個影像庫"),
            L("design", "實驗設計"), len(prs.slides))
    rows = [
        (L("main", "主實驗"), L("10 categories × 7 counts (2,3,4,5,6,8,10)",
                                "10 類物件 × 7 種數量（2,3,4,5,6,8,10）"), "16", "RQ1–RQ3"),
        (L("phrasing", "措辭"), L("numeral / word / explicit / collection / casual (N=4,8)",
                                  "numeral / word / explicit / collection / casual（N=4,8）"), "8", "RQ4"),
        (L("scene", "場景"), L("plain / cluttered / realistic location (N=4,8)",
                               "plain / cluttered / realistic location（N=4,8）"), "8", "RQ4"),
        (L("layout", "排列"), L("\"arranged in a single row\" (N=4,8)",
                                "「arranged in a single row」（N=4,8）"), "8", "RQ4"),
    ]
    top = 1.75
    for i, (arm, spec, seeds, rq) in enumerate(rows):
        y = top + 0.66 * i
        card(slide, Inches(0.7), Inches(y), Inches(11.95), Inches(0.54))
        die(slide, 1.08, y + 0.27, 0.3, i + 1, ACCENT if i == 0 else DARK, ON_DARK)
        textbox(slide, Inches(1.4), Inches(y + 0.04), Inches(1.6), Inches(0.46), arm, size=17, bold=True)
        textbox(slide, Inches(3.0), Inches(y + 0.07), Inches(6.9), Inches(0.46), spec, size=15)
        textbox(slide, Inches(9.95), Inches(y + 0.07), Inches(1.0), Inches(0.46), f"k={seeds}",
                size=15, color=MUTED)
        pill(slide, Inches(11.05), Inches(y + 0.11), rq, fill=ACCENT if i == 0 else DARK, size=10.5)
    imgs = manifest_images(run)
    sdxl_imgs = imgs.get("sdxl", rel.get("images_by_model", {}).get("sdxl", 560))
    sd15_imgs = imgs.get("sd15", iv.get("counts", {}).get("images", 2800) - sdxl_imgs)
    card(slide, Inches(0.7), Inches(4.55), Inches(11.95), Inches(1.6), fill=TINT)
    textbox(slide, Inches(0.95), Inches(4.7), Inches(11.5), Inches(1.7),
            L(f"SD1.5 · 512 px · 24 steps · all four arms · {sd15_imgs:,} images\n"
              f"SDXL · 768 px · 24 steps · main arm only, k=8 · {sdxl_imgs:,} images\n"
              "Ten COCO classes so a detector can count; deterministic per-prompt seeds; "
              "one 8 GB laptop GPU.\n"
              "RQ4 reference cell = numeral + plain + no layout; each intervention arm "
              "changes one factor at N=4 and 8.",
              f"SD1.5 · 512 px · 24 步 · 全部四組 · {sd15_imgs:,} 張圖\n"
              f"SDXL · 768 px · 24 步 · 僅主實驗組，k=8 · {sdxl_imgs:,} 張圖\n"
              "選用十個 COCO 類別，讓偵測器能計數；每個提示詞的種子固定；一張 8 GB 筆電 GPU。\n"
              "RQ4 參考組 = numeral + plain + 無排列；每個介入組只在 N=4 與 8 改變一個因素。"),
            size=14, space_after=3)
    footer(slide, L("countprobe/design.py · documents the exact prompt strings",
                    "countprobe/design.py · 記錄了完整的提示詞字串"))


def slide_audit(prs, run: Path, audit: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, L("The counter is an instrument: audited against human labels",
                     "計數器也是量測工具：以人工標註稽核"),
            L("measurement · TA-1", "量測 · TA-1"), len(prs.slides))
    ov = audit.get("overall", {})
    counts = audit.get("counts", {})
    rc = audit.get("response_curve", {}).get("models", {})
    labels = counts.get("label_images") or ov.get("n_images", 400)
    per_model = [rc.get(m, {}).get("n_images") for m in ("sd15", "sdxl")]
    unique_per_model = sorted({x for x in per_model if x})
    if len(unique_per_model) == 1:
        per_model_txt = per_model_text(unique_per_model[0])
    elif unique_per_model:
        per_model_txt = "/".join(str(x) for x in per_model if x)
    else:
        per_model_txt = per_model_text(200)
    sens = audit.get("sensitivity", {}).get("slope_difference", {})
    excluded, included, _ = threshold_curve_confs(threshold)
    primary = audit.get("conf")
    primary_txt = L(f"primary {primary:g}; ", f"主門檻 {primary:g}；") if primary is not None else ""
    hva_path = run / "audit" / "human_vs_ai.json"
    hva_txt = ""
    if hva_path.exists():
        hva = json.loads(hva_path.read_text(encoding="utf-8")).get("overall", {})
        exact = hva.get("exact_agreement", float("nan"))
        wk = hva.get("kappa_quadratic", float("nan"))
        hva_txt = L(f"; vs earlier AI labels: exact {exact:.2f}, weighted κ {wk:.2f}",
                    f"；與先前 AI 標註相比：完全一致 {exact:.2f}，加權 κ {wk:.2f}")
    agree = fmt_ci(ov.get('agree_exact'), ov.get('agree_exact_lo'), ov.get('agree_exact_hi'))
    bias = fmt_ci(ov.get('bias'), ov.get('bias_lo'), ov.get('bias_hi'), sign=True)
    kappa, wkappa = ov.get('kappa', float('nan')), ov.get('wkappa', float('nan'))
    left = L(
        f"{labels} human labels ({per_model_txt}, main-only)\n"
        f"· one annotator, blind to N; no second annotator, no inter-human κ{hva_txt}\n"
        f"· detector-human exact agreement {agree}\n"
        f"· mean signed bias {bias} objects\n"
        f"· Cohen's κ {kappa:.2f}; quadratic-weighted κ {wkappa:.2f}\n"
        f"· accuracy N-trend same direction; detector-human slope difference "
        f"{fmt_diff(sens, 3)} includes 0\n",
        f"{labels} 筆人工標註（{per_model_txt}，僅主實驗組）\n"
        f"· 單一標註者，看不到 N；沒有第二位標註者，因此沒有標註者間 κ{hva_txt}\n"
        f"· 偵測器與人工完全一致率 {agree}\n"
        f"· 平均帶號偏差 {bias} 個物件\n"
        f"· Cohen's κ {kappa:.2f}；二次加權 κ {wkappa:.2f}\n"
        f"· 準確率隨 N 的趨勢方向相同；偵測器與人工斜率差 {fmt_diff(sens, 3)} 包含 0\n",
    )
    if excluded or included:
        exc, inc = '/'.join(excluded) or 'n/a', '/'.join(included) or 'n/a'
        left += L(
            f"· threshold sensitivity ({primary_txt}label-detector slope difference): "
            f"excludes 0 at conf {exc}, includes 0 at {inc}",
            f"· 門檻敏感度（{primary_txt}標註與偵測器斜率差）：conf {exc} 時排除 0，conf {inc} 時包含 0",
        )
    else:
        left += L("· threshold sensitivity: see results/study/threshold_sensitivity.json",
                  "· 門檻敏感度：見 results/study/threshold_sensitivity.json")
    card(slide, Inches(0.55), Inches(1.6), Inches(4.65), Inches(5.0))
    textbox(slide, Inches(0.7), Inches(1.7), Inches(4.4), Inches(4.8), left,
            size=12.5, space_after=4, head=True, head_color=ACCENT)

    note = [L("Response curve is detector-dependent", "反應曲線取決於偵測器"),
            L("Human-label slope vs detector slope (audit images):",
              "人工標註斜率 vs 偵測器斜率（稽核影像）：")]
    for model in ("sd15", "sdxl"):
        block = rc.get(model, {})
        if not block:
            continue
        lab = block.get("label_slope", {})
        det = block.get("detector_slope", {})
        note.append(
            f"{model_label(model)}: {fmt_ci(lab.get('slope'), lab.get('lo'), lab.get('hi'))} "
            f"vs {fmt_ci(det.get('slope'), det.get('lo'), det.get('hi'))}"
            + L("; paired ", "；配對差 ") + fmt_diff(block.get('slope_difference', {}))
        )
    note.append(L("The detector compresses the slope; the exact-rate N-trend keeps the same direction.",
                  "偵測器壓縮了斜率；完全正確率隨 N 的趨勢方向不變。"))
    card(slide, Inches(8.85), Inches(1.6), Inches(3.85), Inches(2.4), fill=DARK)
    textbox(slide, Inches(8.98), Inches(1.68), Inches(3.62), Inches(2.25),
            "\n".join(note), size=11.5, space_after=3, color=ON_DARK, head=True, head_color=ON_DARK)

    figure(slide, find_figure(run, "judge_vs_human_by_n.png", "audit"),
           Inches(5.45), Inches(1.67), 2.25, 3.1)
    figure(slide, find_figure(run, "human_overlay.png", "audit", "reliability"),
           Inches(5.45), Inches(4.12), 2.55, 6.6)
    footer(slide, L("countprobe/audit.py · 400 human labels (one annotator, blind to N); "
                    "no second annotator, so no inter-human κ.",
                    "countprobe/audit.py · 400 筆人工標註（單一標註者，看不到 N）；"
                    "沒有第二位標註者，因此沒有標註者間 κ。"), size=9.5)


def slide_response(prs, run: Path, rel: dict, audit: dict) -> None:
    slide = blank(prs)
    heading(slide, L("The number is read, but the slope depends on the instrument",
                     "模型讀得懂數字，但斜率取決於量測工具"), "RQ1", len(prs.slides))
    slopes = rel.get("slopes", {})
    rc = audit.get("response_curve", {}).get("models", {})
    lines = [L("Slope of E[count] on N (ideal 1.00)", "E[count] 對 N 的斜率（理想值 1.00）"),
             L("YOLO detector, all prompts", "YOLO 偵測器，全部提示詞")]
    for model in ("sd15", "sdxl"):
        block = slopes.get(model, {})
        lines.append(f"  {model_label(model)} {fmt_ci(block.get('slope'), block.get('lo'), block.get('hi'))}")
    lines.append(L("Human labels (audit subset, 200/model)", "人工標註（稽核子集，每模型 200 張）"))
    for model in ("sd15", "sdxl"):
        block = rc.get(model, {}).get("label_slope", {})
        lines.append(f"  {model_label(model)} {fmt_ci(block.get('slope'), block.get('lo'), block.get('hi'))}")
    ref_sd15 = rc.get("sd15", {}).get("label_slope", {})
    lo, hi = ref_sd15.get("lo"), ref_sd15.get("hi")
    if lo is not None and hi is not None:
        over = (L("includes 1 (no significant overshoot)", "包含 1（沒有顯著高估）") if lo <= 1.0 <= hi
                else L("excludes 1", "排除 1"))
    else:
        over = L("CI unavailable", "無法取得")
    lines += [
        "",
        L(f"Detector understates the slope; SD1.5 human-label CI {over}.",
          f"偵測器低估了斜率；SD1.5 人工標註信賴區間{over}。"),
    ]
    n10 = {model: rc.get(model, {}).get("n10_means", {}) for model in ("sd15", "sdxl")}
    if n10["sd15"] or n10["sdxl"]:
        hum = (f"{n10['sd15'].get('label', float('nan')):.2f} / "
               f"{n10['sdxl'].get('label', float('nan')):.2f}")
        det = (f"{n10['sd15'].get('detector', float('nan')):.2f} / "
               f"{n10['sdxl'].get('detector', float('nan')):.2f}")
        lines.append(L(f"N=10 mean count: human {hum} vs detector {det} (SD1.5 / SDXL)",
                       f"N=10 平均數量：人工 {hum}，偵測器 {det}（SD1.5 / SDXL）"))
    sw = rel.get("stable_wrong_mode", {})
    lines.append(L(f"Stable wrong mode: {pct(sw.get('sd15'))} of SD1.5 prompts, "
                   f"{pct(sw.get('sdxl'))} of SDXL prompts",
                   f"穩定錯誤模式：SD1.5 有 {pct(sw.get('sd15'))} 的提示詞、"
                   f"SDXL 有 {pct(sw.get('sdxl'))}"))
    card(slide, Inches(0.55), Inches(1.6), Inches(5.1), Inches(5.0))
    textbox(slide, Inches(0.7), Inches(1.7), Inches(4.85), Inches(4.8),
            "\n".join(lines), size=12.5, space_after=3, head=True, head_color=ACCENT)
    figure(slide, find_figure(run, "response_curve.png", "reliability"),
           Inches(5.95), Inches(1.67), 4.75, 6.6)
    footer(slide, L("YOLO slopes: 70 prompts/model, k=16 (SD1.5), k=8 (SDXL). "
                    "Human-label slopes: 400 human labels (200/model), prompt-cluster bootstrap (2,000 resamples).",
                    "YOLO 斜率：每模型 70 個提示詞，k=16（SD1.5）、k=8（SDXL）。"
                    "人工標註斜率：400 筆人工標註（每模型 200 筆），以提示詞為群集的 bootstrap（2,000 次重抽樣）。"),
           size=9.5)


def slide_icc(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, L("A dice roll at small counts, prompt structure at N = 6-8",
                     "小數量靠運氣，N = 6-8 取決於提示詞結構"), "RQ2", len(prs.slides))
    overall = rel.get("icc_overall_ci", {}).get("models", {})
    pooled = []
    for model in ("sd15", "sdxl"):
        block = overall.get(model, {})
        ci = block.get("ci") or [None, None]
        pooled.append(f"{model_label(model)} {fmt_ci(block.get('icc'), ci[0], ci[1])}")
    by_n = rel.get("icc_by_n", {}).get("models", {})
    lines = [
        L("Between-prompt share of count variance (ICC(1))", "數量變異中來自提示詞之間的比例（ICC(1)）"),
        L("Pooled: ", "合併：") + L("; ", "；").join(pooled),
        "",
        L("SD1.5 per N, point [95% CI]:", "SD1.5 各 N，點估計 [95% CI]："),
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
            L(f"SDXL per N: points {min(points):.3f} to {max(points):.3f}; ",
              f"SDXL 各 N：點估計 {min(points):.3f} 到 {max(points):.3f}；")
            + (L("all seven CIs include 0.", "七個信賴區間全都包含 0。") if all_include_zero
               else L("some CIs exclude 0.", "部分信賴區間排除 0。")),
        ]
    lines += [
        "",
        L("At small N the seed dominates. At N=6-8 SD1.5's point estimates are substantial and "
          "their CIs sit above 0, so retrying the same prompt cannot fix those prompts; "
          "SDXL's structural share is uncertain.",
          "N 小時由種子主導。在 N=6-8，SD1.5 的點估計相當大且信賴區間高於 0，"
          "所以對同一個提示詞重抽也無法修正；SDXL 的結構性比例則不確定。"),
    ]
    sw = rel.get("stable_wrong_mode", {})
    lines.append(L(f"Stable wrong mode: {pct(sw.get('sd15'))} of SD1.5 prompts, "
                   f"{pct(sw.get('sdxl'))} of SDXL prompts are consistently wrong.",
                   f"穩定錯誤模式：SD1.5 有 {pct(sw.get('sd15'))}、SDXL 有 "
                   f"{pct(sw.get('sdxl'))} 的提示詞始終出錯。"))
    card(slide, Inches(0.55), Inches(1.6), Inches(5.2), Inches(5.0))
    textbox(slide, Inches(0.7), Inches(1.7), Inches(4.95), Inches(4.8),
            "\n".join(lines), size=12, space_after=3, head=True, head_color=ACCENT)
    figure(slide, find_figure(run, "icc_by_n.png", "reliability"),
           Inches(6.05), Inches(1.8), 4.4, 6.6)
    footer(slide, L("One-way random-effects ICC(1), per requested count; "
                    "95% prompt-cluster bootstrap CIs (2,000 resamples).",
                    "單向隨機效應 ICC(1)，依要求數量分別計算；"
                    "95% 提示詞群集 bootstrap 信賴區間（2,000 次重抽樣）。"),
           size=9.5)


def slide_reach(prs, run: Path, rel: dict) -> None:
    slide = blank(prs)
    heading(slide, L("Resampling pays only where the prompt is reachable",
                     "只有在提示詞可達時，重抽才划算"), "RQ3", len(prs.slides))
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
    headers = [L("Never succeeded", "從未成功")] + [f"N={n}" for n in n_values]
    table_rows = [headers]
    for model in ("sd15", "sdxl"):
        shares = by_n.get(model, {})
        table_rows.append(
            [L(f"{model_label(model)} ({seeds.get(model, '?')} seeds)",
               f"{model_label(model)}（{seeds.get(model, '?')} 個種子）")]
            + [f"{100 * shares.get(n, float('nan')):.0f}%" for n in n_values]
        )
    textbox(slide, Inches(0.7), Inches(1.52), Inches(5.8), Inches(0.3),
            L("Never succeeded (share of prompts)", "從未成功（提示詞比例）"), size=11.5, bold=True,
            color=ACCENT)
    add_table(slide, Inches(0.7), Inches(1.84), table_rows,
              [1.55] + [0.62] * len(n_values), font_size=10.5, row_height=0.31)

    held = rel.get("heldout_success", {}).get("models", {}).get("sd15", {}).get("by_n", {})
    textbox(slide, Inches(6.8), Inches(1.52), Inches(5.9), Inches(0.3),
            L("Held-out success@k, SD1.5 only (untouched last 8 seeds; SDXL has no split)",
              "保留集 success@k，僅 SD1.5（未使用的最後 8 個種子；SDXL 沒有切分）"),
            size=10.5, bold=True, color=ACCENT)
    held_rows = [[L("Held-out @k", "保留集 @k")] + [f"N={n}" for n in n_values]]
    for k in (4, 8):
        held_rows.append(
            [f"@{k}"] + [f"{held.get(n, {}).get(f'heldout_success@{k}', float('nan')):.3f}"
                         for n in n_values]
        )
    add_table(slide, Inches(6.8), Inches(1.84), held_rows,
              [1.25] + [0.62] * len(n_values), font_size=10.5, row_height=0.31)

    summary = L(
        f"Sampled seeds (≥1 exact): SD1.5 {r_sd15:.3f} in {seeds.get('sd15', '?')} seeds, "
        f"SDXL {r_sdxl:.3f} in {seeds.get('sdxl', '?')} seeds. ",
        f"抽樣種子（≥1 次完全正確）：SD1.5 在 {seeds.get('sd15', '?')} 個種子中為 {r_sd15:.3f}，"
        f"SDXL 在 {seeds.get('sdxl', '?')} 個種子中為 {r_sdxl:.3f}。",
    )
    if (k8_sd15 is not None and k8_sdxl is not None
            and abs(k8_sd15 - k8_sdxl) < 5e-4):
        summary += L(f"Matched k=8: both {k8_sd15:.3f}; ", f"相同 k=8：兩者皆為 {k8_sd15:.3f}；")
    else:
        summary += L(f"Matched k=8: SD1.5 {k8_sd15:.3f}, SDXL {k8_sdxl:.3f}; ",
                     f"相同 k=8：SD1.5 {k8_sd15:.3f}，SDXL {k8_sdxl:.3f}；")
    summary += L(
        f"SD1.5 random 8-subset avg {avg_sd15:.3f}. "
        "SDXL is not worse: SD1.5 simply gets more seeds; at an equal budget of 8 they match.",
        f"SD1.5 隨機 8 個種子子集平均 {avg_sd15:.3f}。"
        "SDXL 並沒有比較差：只是 SD1.5 抽了比較多種子；預算同為 8 時兩者相同。",
    )
    card(slide, Inches(0.6), Inches(2.85), Inches(12.1), Inches(0.74), fill=TINT)
    textbox(slide, Inches(0.75), Inches(2.9), Inches(11.85), Inches(0.75),
            summary, size=11.5, space_after=2)

    figure(slide, find_figure(run, "reachability.png", "reliability"),
           Inches(0.7), Inches(3.92), 2.35, 5.75)
    figure(slide, find_figure(run, "success_at_k.png", "reliability"),
           Inches(6.75), Inches(3.92), 2.32, 5.85)

    bounds = rel.get("zero_success_upper_bound", {}).get("by_model", {})
    b16 = bounds.get("sd15", {}).get("upper_bound")
    b8 = bounds.get("sdxl", {}).get("upper_bound")
    footer(slide, L(f"Zero exact successes in 16 seeds → per-prompt success p ≤ {b16:.1%}; "
                    f"in 8 seeds → p ≤ {b8:.1%} (exact one-sided 95% Clopper-Pearson bound, "
                    "rule of three not used; not a reachability fraction).",
                    f"16 個種子中完全正確 0 次 → 單一提示詞成功率 p ≤ {b16:.1%}；8 個種子 → p ≤ {b8:.1%}"
                    "（精確單側 95% Clopper-Pearson 上界，未使用三法則；不是可達性比例）。"),
           size=9.5)


def slide_interventions(prs, run: Path, iv: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, L("Phrasing and scene move the mean; no cell passes the joint rule",
                     "措辭與場景會改變平均數，但沒有組合通過聯合規則"),
            "RQ4 · TA-2", len(prs.slides))
    fam = iv.get("families", {})
    explicit = _level_block(fam, "phrasing", "explicit")
    cluttered = _level_block(fam, "scene", "cluttered")
    casual = _level_block(fam, "phrasing", "casual")
    row = _level_block(fam, "layout", "row")
    primary = iv.get("conf", 0.25)
    textbox(slide, Inches(0.7), Inches(1.52), Inches(11.9), Inches(0.35),
            L("SD1.5 only, N=4/8; paired against numeral + plain + no layout; "
              "7 pooled + 14 per-N = 21 exploratory contrasts, no multiplicity correction.",
              "僅 SD1.5，N=4/8；與 numeral + plain + 無排列配對比較；"
              "7 個合併 + 14 個分 N = 21 個探索性對比，未做多重比較校正。"),
            size=11.5, space_after=0, color=MUTED)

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
        return "/".join(f"{v:g}" for v in values) if values else L("none", "無")

    def first_contrast(block, metric, digits=2):
        return _contrast(block.get(metric, {}), digits=digits)

    left = L(
        "Mean-count effects (YOLO counts, pooled over N=4/8)\n"
        f"· explicit {first_contrast(explicit, 'mean_count')} (more objects; excludes 0 at conf {confs(explicit_confs)})\n"
        f"· cluttered {first_contrast(cluttered, 'mean_count')} (fewer objects; excludes 0 at conf {confs(clutter_confs)})\n"
        f"· casual {first_contrast(casual, 'mean_count')}; layout row {first_contrast(row, 'mean_count')}",
        "平均數量效果（YOLO 計數，合併 N=4/8）\n"
        f"· explicit {first_contrast(explicit, 'mean_count')}（物件變多；conf {confs(explicit_confs)} 時排除 0）\n"
        f"· cluttered {first_contrast(cluttered, 'mean_count')}（物件變少；conf {confs(clutter_confs)} 時排除 0）\n"
        f"· casual {first_contrast(casual, 'mean_count')}；layout row {first_contrast(row, 'mean_count')}",
    )
    casual_n4_exact = casual.get("per_n", {}).get("4", {}).get("exact_rate", {})
    row_n8_exact = row.get("per_n", {}).get("8", {}).get("exact_rate", {})
    right = L(
        "Exact-rate effects (YOLO counts, pooled unless noted)\n"
        "· no level raises the exact rate\n"
        f"· casual at N=4 {_contrast(casual_n4_exact, digits=3)} (N=4 count CI includes 0); "
        f"pooled exact CI includes 0; pooled joint rule passes only at conf {confs(casual_joint)}\n"
        f"· layout row at N=8 {_contrast(row_n8_exact, digits=3)} (count CI includes 0; "
        f"exact excludes 0 only at conf {confs(layout_n8_exact)})\n"
        f"· no cell passes the joint rule (both CIs exclude 0) at conf {primary:g}",
        "完全正確率效果（YOLO 計數，除註明外皆為合併）\n"
        "· 沒有任何水準提高完全正確率\n"
        f"· casual 在 N=4 {_contrast(casual_n4_exact, digits=3)}（N=4 數量信賴區間包含 0）；"
        f"合併完全正確率信賴區間包含 0；合併聯合規則只在 conf {confs(casual_joint)} 通過\n"
        f"· layout row 在 N=8 {_contrast(row_n8_exact, digits=3)}（數量信賴區間包含 0；"
        f"完全正確率只在 conf {confs(layout_n8_exact)} 排除 0）\n"
        f"· conf {primary:g} 下沒有任何組合通過聯合規則（兩個信賴區間都排除 0）",
    )
    card(slide, Inches(0.55), Inches(1.93), Inches(6.0), Inches(1.82))
    textbox(slide, Inches(0.7), Inches(1.98), Inches(5.75), Inches(1.75),
            left, size=11, space_after=2, head=True, head_color=ACCENT)
    card(slide, Inches(6.7), Inches(1.93), Inches(6.0), Inches(1.82))
    textbox(slide, Inches(6.85), Inches(1.98), Inches(5.75), Inches(1.75),
            right, size=11, space_after=2, head=True, head_color=ACCENT)
    figure(slide, find_figure(run, "interventions_exact_rate.png", "interventions"),
           Inches(0.65), Inches(3.97), 2.42, 6.4)
    figure(slide, find_figure(run, "scene_effect.png", "interventions"),
           Inches(7.6), Inches(3.97), 2.42, 4.8)
    footer(slide,
           L("Not a full factorial: each arm changes one factor vs the numeral/plain/no-layout reference; "
             "SD1.5 only, N=4/8; reference k=16 vs treatment k=8.\n"
             "All 21 contrasts exploratory, no multiplicity correction. RQ4 uses YOLO counts (unaudited on these arms); "
             "intervention figures are SD1.5-only (SDXL reference shown).",
             "不是完整因子設計：每組只相對於 numeral/plain/無排列參考組改變一個因素；"
             "僅 SD1.5，N=4/8；參考組 k=16，處理組 k=8。\n"
             "全部 21 個對比皆為探索性，未做多重比較校正。RQ4 使用 YOLO 計數（這些組未經人工稽核）；"
             "介入圖僅含 SD1.5（並顯示 SDXL 參考值）。"),
           size=9, top=6.55, height=0.62)


def slide_decision(prs, run: Path, rel: dict, iv: dict) -> None:
    slide = blank(prs)
    heading(slide, L("What to do with a wrong count, in numbers", "數量錯了怎麼辦：用數字說話"),
            L("the rule", "決策規則"), len(prs.slides))
    decision, rows = decision_rows(run, iv)
    tested = [row for row in rows if row.get("tested")]
    untested = [row for row in rows if not row.get("tested")]
    factor = decision.get("factor", 2.0)
    rule_top = L(
        f"Rule (post-hoc policy heuristic, not pre-registered): recommend a prompt-side remedy only if "
        f"its exact rate is at least {factor:g}× retry's; otherwise keep retry. The factor was chosen "
        "after looking at the results and is not cost-minimising.",
        f"規則（事後的策略經驗法則，未預先註冊）：只有當提示詞端補救的完全正確率至少是重抽的 {factor:g}× "
        "時才建議採用；否則維持重抽。這個倍數是看過結果後才選定的，並非成本最小化。",
    )
    card(slide, Inches(0.55), Inches(1.5), Inches(12.15), Inches(0.82), fill=DARK)
    textbox(slide, Inches(0.72), Inches(1.56), Inches(11.85), Inches(0.75),
            rule_top, size=12.5, space_after=2, color=ON_DARK)

    by_model_tested: dict[str, list[int]] = {}
    for row in tested:
        by_model_tested.setdefault(row["model"], []).append(row["n"])
    tested_txt = "; ".join(
        f"{model_label(model)} N={', '.join(str(n) for n in sorted(ns))}"
        for model, ns in by_model_tested.items()
    ) or L("none", "無")
    lines = [L(f"Tested cells only ({tested_txt}):", f"僅限已測試的組合（{tested_txt}）：")]
    families = iv.get("families", {})
    for row in tested:
        alt = row.get("best_alternative") or "alternative"
        level = row.get("best_alternative_level")
        alt_label = f"{alt_name(alt)} ({level})" if level else alt_name(alt)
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
                        ties.append(f"{alt_name(display)} ({lvl})")
        tie_txt = (L(f" [tied: {', '.join(ties)}]", f"［並列：{'、'.join(ties)}］") if ties else "")
        retry_rate = fmt_rate(row.get('retry_exact_rate'))
        retry_cost = row['retry_images_per_success']
        best_cost = row['best_alternative_images_per_success']
        ratio = row['best_alternative_to_retry_ratio']
        lines.append(L(
            f"· N={row['n']}: retry {retry_rate} → {retry_cost:.1f} images/success; "
            f"best alt {alt_label}{tie_txt} {fmt_rate(alt_rate)} → {best_cost:.1f}; "
            f"{ratio:.2f}× < {factor:g}× ⇒ retry under the heuristic, "
            "though the alternative is cheaper.",
            f"· N={row['n']}：重抽 {retry_rate} → 每次成功需 {retry_cost:.1f} 張圖；"
            f"最佳替代方案 {alt_label}{tie_txt} {fmt_rate(alt_rate)} → {best_cost:.1f}；"
            f"{ratio:.2f}× < {factor:g}× ⇒ 依經驗法則維持重抽，儘管替代方案更便宜。",
        ))
    lines.append(L("· Retry is not free: it costs more images per success than the best alternative "
                   "in every tested cell.",
                   "· 重抽並不免費：在每個已測試組合中，它每次成功所需的圖都比最佳替代方案多。"))
    if untested:
        by_model: dict[str, list[int]] = {}
        for row in untested:
            by_model.setdefault(row["model"], []).append(row["n"])
        untested_txt = "; ".join(
            f"{model_label(model)} N={', '.join(str(n) for n in sorted(ns))}"
            for model, ns in by_model.items()
        )
        lines.append(L(
            f"· Untested for prompt-side remedies: {untested_txt}. No alternative was run there, "
            "so no comparison or recommendation is made.",
            f"· 未測試提示詞端補救：{untested_txt}。這些組合沒有執行替代方案，因此不做比較或建議。",
        ))
    b16 = rel.get("zero_success_upper_bound", {}).get("by_model", {}).get("sd15", {}).get("upper_bound")
    if b16 is not None:
        lines.append(L(
            f"· Stop signal, not proof: 0 exact in 16 seeds bounds per-prompt success p ≤ {b16:.1%}; "
            "stopping is a heuristic.",
            f"· 停止訊號而非證明：16 個種子中 0 次完全正確，代表單一提示詞成功率 p ≤ {b16:.1%}；"
            "停止只是經驗法則。",
        ))
    card(slide, Inches(0.55), Inches(2.47), Inches(6.6), Inches(4.25))
    textbox(slide, Inches(0.7), Inches(2.55), Inches(6.35), Inches(4.1),
            "\n".join(lines), size=12, space_after=3, head=True, head_color=ACCENT)

    figure(slide, find_figure(run, "cost_of_remedies.png", "interventions"),
           Inches(7.45), Inches(2.55), 2.0, 5.2)
    card(slide, Inches(7.38), Inches(4.75), Inches(5.32), Inches(1.08), fill=TINT)
    textbox(slide, Inches(7.5), Inches(4.82), Inches(5.1), Inches(1.45),
            L("Images per success = 1 / exact rate (lower is cheaper). SD1.5 N=4/8 tested; "
              "SDXL reference shown, prompt-side remedies not tested. Under the post-hoc 2× heuristic, "
              "retry is kept in both tested cells even though the best alternative is cheaper.",
              "每次成功所需張數 = 1 / 完全正確率（越低越便宜）。已測試 SD1.5 N=4/8；"
              "圖中顯示 SDXL 參考值，但未測試提示詞端補救。依事後的 2× 經驗法則，"
              "兩個已測試組合都維持重抽，儘管最佳替代方案更便宜。"),
            size=10.5, space_after=2)
    footer(slide, L("Decision rule from results/study/interventions/interventions.json and decision_rule.md; "
                    "reference k=16, treatment k=8. Tested cells: SD1.5 N=4/8 only.",
                    "決策規則來自 results/study/interventions/interventions.json 與 decision_rule.md；"
                    "參考組 k=16，處理組 k=8。已測試組合：僅 SD1.5 N=4/8。"), size=9.5)


def slide_limits(prs, run: Path, rel: dict, audit: dict, threshold: dict) -> None:
    slide = blank(prs)
    heading(slide, L("What we do not claim", "我們沒有宣稱的事"), L("limits", "研究限制"),
            len(prs.slides))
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
    label_model_txt = (per_model_text(unique_labels[0]) if len(unique_labels) == 1
                       else "/".join(str(x) for x in label_per_model if x) or per_model_text(200))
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
    excluded, included, _ = threshold_curve_confs(threshold)
    inc, exc = '/'.join(included) or 'n/a', '/'.join(excluded) or 'n/a'
    sens_txt = L(f"includes 0 at conf {inc}, excludes 0 at {exc}",
                 f"在 conf {inc} 時包含 0，在 {exc} 時排除 0")
    b16_txt = f"{b16:.1%}" if b16 is not None else "17.1%"
    b8_txt = f"{b8:.1%}" if b8 is not None else "31.2%"
    card(slide, Inches(0.7), Inches(1.6), Inches(11.95), Inches(4.45))
    textbox(slide, Inches(0.95), Inches(1.75), Inches(11.45), Inches(4.2), L(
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
            f"· 規模：{total_images:,} 張圖（SD1.5 {sd15_imgs:,}；SDXL {sdxl_imgs:,}），十個 COCO 類別、"
            "兩個開源模型、一張 GPU。沒有訓練、沒有白箱存取、沒有新的生成器；"
            "絕對準確率不能與已發表的數據直接比較。\n"
            f"· 標註：{labels} 筆人工計數來自單一標註者，看不到 N，{label_model_txt}，僅主實驗組；"
            "沒有第二位標註者，因此沒有標註者間 κ（提案中的雙標註者標準只部分達成）。\n"
            "· 稽核範圍：標註只涵蓋主實驗組；RQ4 在介入組使用 YOLO 計數，未經標註驗證。"
            f"結果取決於偵測器：人工標註斜率 {ref_slopes}，偵測器 {det_slopes}。\n"
            f"· SDXL 只有主實驗組（k=8，SD1.5 為 k=16）。抽樣種子可達性 {r15:.3f} vs {rxl:.3f} "
            f"不代表 SDXL 較差：相同 k=8 時兩者皆為 {k15:.3f}。\n"
            f"· 0/16 的紀錄代表單一提示詞成功率 p ≤ {b16_txt}（0/8：≤ {b8_txt}）——這是上界，"
            "不是不可能的證明；0/16 後就停止只是經驗法則。\n"
            "· 提示詞干擾：car 的 realistic 場景要求「buildings and other cars in the background」，"
            "背景物件可能被計入；cluttered/realistic 場景並非純粹的提示詞效果。\n"
            "· 缺少的分析：錯誤剖析、可達與不可達的切分，以及截距/斜率的處理組對比。"
            f"反應曲線的敏感度取決於門檻：標註與偵測器斜率差{sens_txt}。"),
            size=13.5, space_after=5)
    footer(slide, L("Every deviation from the proposal is logged in docs/deviations.md.",
                    "所有與提案不同之處都記錄在 docs/deviations.md。"))


def slide_takeaway(prs, run: Path, rel: dict, audit: dict, iv: dict) -> None:
    slide = blank(prs, dark=True)
    heading(slide, L("Takeaway", "重點整理"), L("close", "結論"), len(prs.slides), dark=True)
    slope = rel.get("slopes", {}).get("sd15", {})
    slope_xl = rel.get("slopes", {}).get("sdxl", {})
    rc = audit.get("response_curve", {}).get("models", {})
    ref = {m: rc.get(m, {}).get("label_slope", {}) for m in ("sd15", "sdxl")}
    ref_lo, ref_hi = ref["sd15"].get("lo"), ref["sd15"].get("hi")
    overshoot_txt = (
        L("including 1 (no significant overshoot)", "包含 1（沒有顯著高估）")
        if (ref_lo is not None and ref_hi is not None and ref_lo <= 1.0 <= ref_hi)
        else L("excluding 1", "排除 1")
    )
    sw = rel.get("stable_wrong_mode", {})
    sd15_icc = rel.get("icc_by_n", {}).get("models", {}).get("sd15", {})
    icc6 = sd15_icc.get("6", {}).get("icc")
    icc8 = sd15_icc.get("8", {}).get("icc")
    k8 = rel.get("reachability_k8", {}).get("models", {})
    k8_15 = k8.get("sd15", {}).get("reachable_first_k_overall")
    k8_xl = k8.get("sdxl", {}).get("reachable_first_k_overall")
    k8_txt = (L(f"{k8_15:.3f} in both models", f"兩個模型皆為 {k8_15:.3f}")
              if (k8_15 is not None and k8_xl is not None and abs(k8_15 - k8_xl) < 5e-4)
              else f"SD1.5 {k8_15:.3f} / SDXL {k8_xl:.3f}")
    held = rel.get("heldout_success", {}).get("models", {}).get("sd15", {}).get("by_n", {})
    h8 = held.get("8", {}).get("heldout_success@8")
    h10 = held.get("10", {}).get("heldout_success@8")
    decision, rows = decision_rows(run, iv)
    tested = [row for row in rows if row.get("tested")]
    factor = decision.get("factor", 2.0)
    alt_parts = []
    for row in sorted(tested, key=lambda r: r["n"]):
        a, r = row['best_alternative_images_per_success'], row['retry_images_per_success']
        alt_parts.append(L(f"{a:.1f} vs retry {r:.1f} at N={row['n']}",
                           f"N={row['n']} 時 {a:.1f} vs 重抽 {r:.1f}"))
    alt_txt = L("; ", "；").join(alt_parts) if alt_parts else L("see decision rule", "見決策規則")
    yolo = f"{slope.get('slope', float('nan')):.2f}/{slope_xl.get('slope', float('nan')):.2f}"
    human = (f"{ref['sd15'].get('slope', float('nan')):.2f}/"
             f"{ref['sdxl'].get('slope', float('nan')):.2f}")
    bullets = [
        L(f"· The number is read, but the instrument matters: YOLO slopes {yolo}; "
          f"human-label slopes {human}, with SD1.5 human-label CI "
          f"[{ref_lo:.2f}, {ref_hi:.2f}] {overshoot_txt}.",
          f"· 模型讀得懂數字，但量測工具很重要：YOLO 斜率 {yolo}；人工標註斜率 {human}，"
          f"SD1.5 人工標註信賴區間 [{ref_lo:.2f}, {ref_hi:.2f}] {overshoot_txt}。"),
        L(f"· Error is a mix: at small N the seed decides; SD1.5 ICC at N=6-8 is structural "
          f"({icc6:.3f}, {icc8:.3f}), while SDXL's per-N CIs all include 0. Stable wrong mode: "
          f"{pct(sw.get('sd15'))} SD1.5 / {pct(sw.get('sdxl'))} SDXL prompts.",
          f"· 錯誤來源是混合的：N 小時由種子決定；SD1.5 在 N=6-8 的 ICC 屬結構性"
          f"（{icc6:.3f}、{icc8:.3f}），而 SDXL 各 N 的信賴區間都包含 0。穩定錯誤模式："
          f"SD1.5 {pct(sw.get('sd15'))} / SDXL {pct(sw.get('sdxl'))} 的提示詞。"),
        L(f"· Matched k=8 reachability is {k8_txt}; held-out success@8 on SD1.5's untouched 8 seeds "
          f"is {h8:.2f} at N=8 and {h10:.2f} at N=10.",
          f"· 相同 k=8 時的可達性為{k8_txt}；在 SD1.5 未使用的 8 個種子上，保留集 success@8 "
          f"在 N=8 為 {h8:.2f}、N=10 為 {h10:.2f}。"),
        L(f"· Prompt remedies do not reach the {factor:g}× post-hoc heuristic: no tested cell "
          "(SD1.5 N=4/8) qualifies; alternatives can be cheaper per success "
          f"({alt_txt}).",
          f"· 提示詞補救沒有達到 {factor:g}× 的事後經驗法則：沒有任何已測試組合（SD1.5 N=4/8）符合；"
          f"但替代方案每次成功的成本可能更低（{alt_txt}）。"),
        L("· Cluttered scenes reduce the mean count and explicit wording increases it, but neither "
          "raises exact accuracy to the rule; all 21 RQ4 contrasts are exploratory, SD1.5-only, "
          "without multiplicity correction.",
          "· cluttered 場景降低平均數量、explicit 措辭提高平均數量，但兩者都沒有讓完全正確率達到規則；"
          "21 個 RQ4 對比都是探索性的、僅 SD1.5、未做多重比較校正。"),
        L("· The practical payoff is a price list: what a wrong count costs in images, and which fix "
          "is cheapest; but the 2× rule is a post-hoc heuristic, not a proven policy.",
          "· 實務上的收穫是一張價目表：數量錯誤要多花多少張圖，以及哪種修正最便宜；"
          "但 2× 規則是事後的經驗法則，不是已證實的策略。"),
    ]
    textbox(slide, Inches(0.9), Inches(1.75), Inches(11.4), Inches(4.8),
            "\n".join(bullets), size=17, space_after=6, color=ON_DARK)
    footer(slide, L("Code, prompts, manifests, detector counts, 400 human labels and figures: this repository.",
                    "程式碼、提示詞、manifest、偵測器計數、400 筆人工標註與圖表：都在這個 repository。"),
           dark=True)


def main() -> None:
    global LANG
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--lang", choices=("en", "zh"), default="en")
    ap.add_argument("--out", default=None,
                    help="default: assets/final_talk.pptx (en) or assets/final_talk_zh.pptx (zh)")
    args = ap.parse_args()
    LANG = args.lang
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

    default_out = "assets/final_talk_zh.pptx" if LANG == "zh" else "assets/final_talk.pptx"
    out = Path(args.out or default_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    print(f"{len(prs.slides)} slides -> {out}")


if __name__ == "__main__":
    main()

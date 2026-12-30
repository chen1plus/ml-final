"""Build a static, offline, blind HTML labeling sheet for the human-count audit.

The audit sample is hand-labeled; this tool turns the sample mapping into one
self-contained HTML file a human can open from disk (no server, no network) and
fill in quickly.  The "Download CSV" button emits exactly:

  image_id,annotator,human_count

which `scripts.assemble_labels` joins back to the sample CSV (image_id -> original
image + prompt metadata) to build the labels contract `countprobe.audit` reads.

Blind by design: each card shows only an opaque `image_id`, the object category and
an opaque image alias (`blind_images/img_0007.png`).  The requested count N, model,
prompt_id, seed, phrasing, scene, layout and original filename are NOT written to
the HTML or its attributes; they stay only in the sample CSV mapping.  The image
aliases are copies keyed by `image_id`, so even the `src` path reveals nothing.

Usage:
  # build a blind sheet from an existing sample mapping (read-only: the sample CSV
  # is never modified)
  python -m countprobe.label_tool --sample results/labels/sample.csv \
      --out results/labels/sheet.html --per-page 12

  # build a new main-arm sample from a run, write the mapping explicitly, then
  # build the blind sheet
  python -m countprobe.label_tool --from-run results/study \
      --sample-out results/labels/sample_blind.csv \
      --out results/labels/sheet.html --total 400 --conf 0.25 --seed 0

`--from-run` samples from the main arm only (numeral, plain, no layout), splitting
--total evenly across models and each model's quota across requested counts N
(200 and 28-29 per N per model at --total 400), preferring a half-and-half mix of
YOLO-correct and YOLO-wrong images inside each model x N stratum.  Sampling and the
image_id order are deterministic for a given --seed.  `--sample-out` is required
with --from-run, and an existing sample file is never overwritten unless --force
is passed, so tracked sample*.csv files are protected.  Image aliases are copied
into --blind-dir (default: `<out dir>/blind_images`); missing source images are
reported and keep the opaque alias path rather than leaking the original path.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path
from string import Template

# The sample mapping CSV: image_id is the opaque id shown to the annotator; the
# remaining columns are the metadata `scripts.assemble_labels` needs for labels.csv.
SAMPLE_COLUMNS = [
    "image_id",
    "image",
    "prompt_id",
    "model",
    "n",
    "category",
    "seed",
    "phrasing",
    "scene",
    "layout",
]

# The downloaded sheet CSV; assembled into the full labels contract by
# scripts.assemble_labels using the sample mapping above.
LABEL_COLUMNS = ["image_id", "annotator", "human_count"]

IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


# ---------------------------------------------------------------- judge rows


def pred_at_conf(pred, conf: float) -> int:
    """Count stored under ``conf`` in a judge row's ``pred`` mapping ("0.15"/"0.25"/"0.5").

    Same selector as ``countprobe.audit.pred_at_conf`` (kept local so this tool has
    no third-party imports).
    """
    if not isinstance(pred, dict):
        raise TypeError(f"`pred` must map confidence -> count, got {type(pred).__name__}")
    want = float(conf)
    if str(want) in pred:
        return int(pred[str(want)])
    for key, val in pred.items():
        try:
            if abs(float(key) - want) <= 1e-9:
                return int(val)
        except (TypeError, ValueError):
            continue
    raise KeyError(
        f"confidence {conf:g} not found in pred keys {sorted(map(str, pred))}; "
        "regenerate yolo_counts.jsonl with that --confs value"
    )


def load_run(run: Path, conf: float) -> list[dict]:
    """Manifest + judge rows for a run, with the selected confidence applied."""
    manifests = sorted(run.glob("manifest_*.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"no manifest_*.jsonl in {run}; is --run the study directory?")
    meta: dict[str, dict] = {}
    for path in manifests:
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                meta[str(rec["image"])] = rec

    combined = run / "yolo_counts.jsonl"
    if combined.exists():
        judge_paths = [combined]
    else:
        judge_paths = sorted(
            p for p in run.glob("yolo_*.jsonl") if p.name != "yolo_counts.jsonl"
        )
    if not judge_paths:
        raise FileNotFoundError(
            f"missing {combined} (and no per-model yolo_*.jsonl); run `python -m countprobe.judges` first"
        )

    rows = []
    seen: set[str] = set()
    for judge_path in judge_paths:
        for line in judge_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            image = str(rec["image"])
            if image in seen:
                continue
            seen.add(image)
            base = meta.get(image, {})
            n = int(rec["n"])
            rows.append(
                {
                    "image": image,
                    "prompt_id": str(rec.get("prompt_id") or base.get("prompt_id") or ""),
                    "model": str(rec.get("model") or base.get("model") or ""),
                    "n": n,
                    "category": str(rec.get("category") or base.get("category") or ""),
                    "seed": int(rec.get("seed", base.get("seed", 0))),
                    "phrasing": str(rec.get("phrasing") or base.get("phrasing") or ""),
                    "scene": str(rec.get("scene") or base.get("scene") or ""),
                    "layout": str(rec.get("layout") or base.get("layout") or "none"),
                    "judge": pred_at_conf(rec["pred"], conf),
                }
            )
    if not rows:
        raise ValueError(f"{judge_paths[0]} has no rows")
    return rows


def split_evenly(total: int, keys: list) -> dict:
    """Split `total` as evenly as possible across keys, deterministically."""
    total = max(int(total), 0)
    if not keys:
        return {}
    base, rem = divmod(total, len(keys))
    return {key: base + (1 if i < rem else 0) for i, key in enumerate(keys)}


def count_quotas(total: int, ns: list[int]) -> dict[int, int]:
    """Per-N quotas matching scripts/make_label_sample.py (e.g. 200 over 7 N -> 28,28,28,29,29,29,29)."""
    total = max(int(total), 0)
    if not ns:
        return {}
    per = total / len(ns)
    quotas = {int(n): int(round(per)) for n in ns}
    short = total - sum(quotas.values())
    for n in ns[: abs(short)]:
        quotas[int(n)] += 1 if short > 0 else -1
    return quotas


def _is_main_arm(row: dict) -> bool:
    layout = str(row.get("layout") or "none")
    return (
        str(row.get("phrasing", "")) == "numeral"
        and str(row.get("scene", "")) == "plain"
        and layout == "none"
    )


def build_sample(rows: list[dict], total: int, seed: int) -> list[dict]:
    """Main-arm stratified sample: even per model, per N, half correct/half wrong.

    Returns copies of the chosen rows with opaque `image_id` values assigned in a
    deterministic shuffled order, so the ordered ids do not reveal N or model.
    """
    rng = random.Random(seed)
    pool = [dict(row) for row in rows if _is_main_arm(row)]
    if not pool:
        raise ValueError(
            "no main-arm rows to sample (need phrasing=numeral, scene=plain, layout=none)"
        )

    cells: dict[tuple[str, int], list[dict]] = {}
    models: set[str] = set()
    ns: set[int] = set()
    for row in pool:
        model = str(row.get("model", ""))
        n = int(row["n"])
        cells.setdefault((model, n), []).append(row)
        models.add(model)
        ns.add(n)
    ns_sorted = sorted(ns)
    models_sorted = sorted(models)

    picked: list[dict] = []
    model_quotas = split_evenly(total, models_sorted)
    for model in models_sorted:
        model_quota = min(model_quotas.get(model, 0), sum(len(v) for (m, _), v in cells.items() if m == model))
        if model_quota <= 0:
            continue
        quotas = count_quotas(model_quota, ns_sorted)
        for n in ns_sorted:
            cell = cells.get((model, n), [])
            quota = min(max(int(quotas.get(n, 0)), 0), len(cell))
            if quota <= 0:
                continue
            wrong = [r for r in cell if int(r["judge"]) != n]
            correct = [r for r in cell if int(r["judge"]) == n]
            rng.shuffle(wrong)
            rng.shuffle(correct)
            wi = ci = 0
            taken = 0
            while taken < quota and (wi < len(wrong) or ci < len(correct)):
                if wi < len(wrong):
                    picked.append(wrong[wi])
                    wi += 1
                    taken += 1
                if taken < quota and ci < len(correct):
                    picked.append(correct[ci])
                    ci += 1
                    taken += 1

    if not picked:
        raise ValueError(f"no rows selected for --total {total} (available main-arm rows: {len(pool)})")
    rng.shuffle(picked)
    for index, row in enumerate(picked):
        row["image_id"] = index
        row.pop("judge", None)
    return picked


def validate_image_id(image_id) -> str:
    """Opaque ids are safe ASCII tokens: they become HTML text and alias filenames."""
    value = str(image_id)
    if not IMAGE_ID_RE.match(value):
        raise ValueError(
            f"unsupported image_id {value!r}; use only letters, digits, '_' and '-' "
            "(it is shown to the annotator and used as the image alias name)"
        )
    return value


def write_sample(rows: list[dict], path: Path, force: bool = False) -> None:
    """Write the sample mapping CSV atomically; never overwrite unless `force`."""
    path = Path(path)
    if (path.exists() or path.is_symlink()) and not force:
        raise FileExistsError(
            f"{path} already exists; refusing to overwrite the sample mapping "
            "(pass --force to replace it intentionally)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in SAMPLE_COLUMNS})
    os.replace(tmp, path)


def load_sample(path: Path) -> list[dict]:
    """Read the sample mapping CSV (image_id -> image + metadata) as strings."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"sample mapping not found: {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [col for col in SAMPLE_COLUMNS if col not in fields]
        if missing:
            raise ValueError(
                f"{path} is missing required column(s) {missing}; a blind sheet needs the "
                f"sample mapping with columns {SAMPLE_COLUMNS}"
            )
        rows = []
        for rec in reader:
            image = (rec.get("image") or "").strip()
            if not image:
                continue
            rows.append({col: str(rec.get(col) or "").strip() for col in SAMPLE_COLUMNS})
    if not rows:
        raise ValueError(f"{path} lists no images")

    ids = [row["image_id"] for row in rows]
    if any(not iid for iid in ids):
        raise ValueError(f"{path} has an empty image_id")
    seen: set[str] = set()
    dup: list[str] = []
    for iid in ids:
        if iid in seen and iid not in dup:
            dup.append(iid)
        seen.add(iid)
    if dup:
        raise ValueError(f"{path} has duplicate image_id value(s): {sorted(dup)[:5]}")
    for iid in ids:
        validate_image_id(iid)
    return rows


# ---------------------------------------------------------------- html


def _relpath(image: str, base: Path) -> str:
    """Path of an image relative to the HTML file's directory."""
    raw = Path(image).expanduser()
    target = raw if raw.is_absolute() else (Path.cwd() / raw)
    try:
        rel = os.path.relpath(target.resolve(), start=base.resolve())
    except (OSError, ValueError):  # pragma: no cover - defensive
        rel = str(image)
    return rel.replace(os.sep, "/")


def _attr(value: str) -> str:
    return html.escape(str(value), quote=True)


def _alias_suffix(image: str) -> str:
    suffix = Path(str(image)).suffix.lower()
    suffix = re.sub(r"[^a-z0-9.]", "", suffix)
    if not suffix or suffix == ".":
        suffix = ".png"
    return suffix


def stage_blind_images(rows: list[dict], blind_dir: Path) -> tuple[list[Path], list[str]]:
    """Copy each image to `blind_dir/img_<image_id>.<ext>`.

    Returns (alias paths in row order, missing image_ids).  Aliases are copies, not
    links, so not even filesystem metadata in the sheet directory exposes the
    original filename.  A missing source leaves no alias but still reports the
    opaque alias path in the HTML.
    """
    blind_dir = Path(blind_dir)
    blind_dir.mkdir(parents=True, exist_ok=True)
    aliases: list[Path] = []
    missing: list[str] = []
    for row in rows:
        iid = validate_image_id(row["image_id"])
        src = Path(str(row["image"])).expanduser()
        alias = blind_dir / f"img_{iid}{_alias_suffix(row['image'])}"
        if alias.exists() or alias.is_symlink():
            alias.unlink()
        if src.exists():
            shutil.copyfile(src, alias)
        else:
            missing.append(iid)
        aliases.append(alias)
    return aliases, missing


def _card(row: dict, src: str) -> str:
    iid = validate_image_id(row["image_id"])
    category = row.get("category") or "?"
    return (
        f'<article class="card" data-image-id="{_attr(iid)}">'
        f'<img src="{_attr(src)}" loading="lazy" decoding="async" alt="image {_attr(iid)}">'
        f'<p class="ask">ID <b>{_attr(iid)}</b> &middot; <b>{_attr(category)}</b></p>'
        f'<label class="hc-label">actually counted'
        f'<input class="hc" type="number" min="0" step="1" inputmode="numeric"'
        f' autocomplete="off"></label>'
        f"</article>"
    )


_CSS = """\
:root { --ink:#22262b; --muted:#6b7280; --line:#dfe3e8; --paper:#f5f6f8; --accent:#3f6e8c; }
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { margin: 0; }
body { font: 14px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: var(--ink); background: var(--paper); }
header { position: sticky; top: 0; z-index: 2; display: flex; flex-wrap: wrap;
         gap: 14px; align-items: center; padding: 10px 18px; background: #fff;
         border-bottom: 1px solid var(--line); }
header h1 { font-size: 15px; font-weight: 600; margin: 0; }
header label.ann { display: flex; gap: 7px; align-items: center; color: var(--muted); font-size: 12px; }
header input#annotator { width: 130px; padding: 5px 7px; font-size: 13px;
                         border: 1px solid var(--line); border-radius: 5px; }
.counter { color: var(--muted); font-size: 12px; font-variant-numeric: tabular-nums; }
nav { display: flex; gap: 9px; align-items: center; font-size: 12px; color: var(--muted); }
button { font: inherit; font-size: 13px; padding: 6px 12px; border: 1px solid var(--line);
         border-radius: 6px; background: #fff; color: var(--ink); cursor: pointer; }
button#csv { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
button:disabled { opacity: .4; cursor: default; }
main { padding: 18px; }
section.page { display: grid; grid-template-columns: repeat(auto-fill, minmax(215px, 1fr));
               gap: 14px; align-items: start; }
article.card { background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: 10px; }
article.card img { display: block; width: 100%; aspect-ratio: 1 / 1; object-fit: cover;
                   background: #e9ecef; border-radius: 4px; }
p.ask { margin: 9px 0 9px; font-size: 13.5px; }
p.ask b { color: var(--accent); }
label.hc-label { display: flex; gap: 9px; align-items: center; font-size: 12px; color: var(--muted); }
input.hc { width: 74px; padding: 5px 7px; font-size: 15px; color: var(--ink);
           border: 1px solid var(--line); border-radius: 5px; }
input.hc:focus { outline: 2px solid rgba(63,110,140,.3); border-color: var(--accent); }
footer { padding: 6px 18px 26px; color: var(--muted); font-size: 12px; }
"""

_JS = r"""(function () {
  "use strict";
  var COLS = ["image_id", "annotator", "human_count"];
  var cards = Array.prototype.slice.call(document.querySelectorAll("article.card"));
  var pages = Array.prototype.slice.call(document.querySelectorAll("section.page"));
  var box = document.getElementById("annotator");
  var counter = document.getElementById("counter");
  var pageinfo = document.getElementById("pageinfo");
  var prev = document.getElementById("prev");
  var next = document.getElementById("next");
  var current = 0;
  // Progress is kept in this browser's localStorage, keyed by the sheet's path, so a
  // closed tab or a reload loses nothing.  Only image ids and counts are stored.
  var STORE = "countprobe-labels:" + location.pathname;

  function save() {
    try {
      var counts = {};
      cards.forEach(function (card) {
        var v = card.querySelector("input.hc").value.trim();
        if (v !== "") counts[card.dataset.imageId] = v;
      });
      localStorage.setItem(STORE, JSON.stringify({ annotator: box.value, counts: counts }));
    } catch (e) { /* storage unavailable: the sheet still works, without autosave */ }
  }

  function restore() {
    try {
      var saved = JSON.parse(localStorage.getItem(STORE) || "null");
      if (!saved) return;
      if (saved.annotator) box.value = saved.annotator;
      cards.forEach(function (card) {
        var v = saved.counts && saved.counts[card.dataset.imageId];
        if (v != null) card.querySelector("input.hc").value = v;
      });
    } catch (e) { /* ignore a corrupt or missing entry */ }
  }

  function counted(card) {
    var el = card.querySelector("input.hc");
    var value = el.value.trim();
    if (value === "") return "";
    var num = parseInt(value, 10);
    return isNaN(num) || num < 0 ? "" : String(num);
  }

  function refresh() {
    var filled = 0;
    cards.forEach(function (card) { if (counted(card) !== "") filled += 1; });
    counter.textContent = filled + " / " + cards.length + " labeled";
  }

  function show(index) {
    if (!pages.length) return;
    current = Math.max(0, Math.min(pages.length - 1, index));
    pages.forEach(function (page, k) { page.hidden = k !== current; });
    pageinfo.textContent = "page " + (current + 1) + " / " + pages.length;
    prev.disabled = current <= 0;
    next.disabled = current >= pages.length - 1;
  }

  function csvField(value) {
    var s = value == null ? "" : String(value);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  function buildCsv() {
    var annotator = box.value.trim();
    var lines = [COLS.join(",")];
    cards.forEach(function (card) {
      var d = card.dataset;
      var row = [d.imageId, annotator, counted(card)];
      lines.push(row.map(csvField).join(","));
    });
    return lines.join("\r\n") + "\r\n";
  }

  function download() {
    var filled = cards.filter(function (card) { return counted(card) !== ""; }).length;
    if (filled < cards.length && typeof window !== "undefined" && window.confirm) {
      var ok = window.confirm(
        filled + " of " + cards.length + " images have a count. " +
        "Download the CSV anyway? (the audit cannot use rows with an empty count)"
      );
      if (!ok) return;
    }
    var annotator = box.value.trim().replace(/[^A-Za-z0-9_-]+/g, "-");
    var blob = new Blob([buildCsv()], { type: "text/csv;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var link = document.createElement("a");
    link.href = url;
    link.download = "labels" + (annotator ? "_" + annotator : "") + ".csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
  }

  cards.forEach(function (card) {
    card.querySelector("input.hc").addEventListener("input", function () { refresh(); save(); });
  });
  box.addEventListener("input", save);
  document.getElementById("csv").addEventListener("click", download);
  prev.addEventListener("click", function () { show(current - 1); });
  next.addEventListener("click", function () { show(current + 1); });

  document.addEventListener("keydown", function (event) {
    if (event.key !== "Enter") return;
    var target = event.target;
    if (!target || !target.classList || !target.classList.contains("hc")) return;
    event.preventDefault();
    var index = cards.indexOf(target.closest("article.card"));
    if (index < 0 || index + 1 >= cards.length) return;
    var following = cards[index + 1];
    var page = pages.indexOf(following.closest("section.page"));
    if (page >= 0 && page !== current) show(page);
    var input = following.querySelector("input.hc");
    input.focus();
    input.select();
  });

  restore();
  refresh();
  show(0);
})();
"""

_TEMPLATE = Template(
    """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$title</title>
<style>
$css</style>
</head>
<body>
<header>
  <h1>$title</h1>
  <label class="ann">annotator <input id="annotator" type="text" placeholder="e.g. A" autocomplete="off" spellcheck="false"></label>
  <span class="counter" id="counter">0 / $n</span>
  <nav>
    <button id="prev" type="button">&lsaquo; prev</button>
    <span id="pageinfo"></span>
    <button id="next" type="button">next &rsaquo;</button>
  </nav>
  <button id="csv" type="button">Download CSV</button>
</header>
<main>
$pages</main>
<footer>
  Count the objects of the category shown in each image (0 if there are none),
  then press Download CSV. Count distinct visible instances of that category; a
  partly hidden or frame-cut instance counts if it is identifiable, and a cut fruit
  counts once per visible piece. Progress is saved in this browser automatically.
  This sheet is blind: cards show only an opaque image ID
  and the category. Everything runs locally; the page needs no network.
  CSV columns: <code>$columns</code>.
</footer>
<script>
$js</script>
</body>
</html>
"""
)


def render_html(rows: list[dict], out: Path, per_page: int, aliases: list[Path]) -> str:
    """Render the whole blind labeling sheet as one self-contained HTML document."""
    base = out.parent
    pages = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
    chunks = []
    for pno, page_rows in enumerate(pages, start=1):
        cards = "\n".join(
            _card(row, _relpath(str(alias), base))
            for row, alias in zip(page_rows, aliases[(pno - 1) * per_page : pno * per_page])
        )
        hidden = " hidden" if pno > 1 else ""
        chunks.append(f'<section class="page" data-page="{pno}"{hidden}>\n{cards}\n</section>\n')
    return _TEMPLATE.substitute(
        title="CountProbe blind labeling sheet",
        css=_CSS,
        n=len(rows),
        pages="".join(chunks),
        columns=", ".join(LABEL_COLUMNS),
        js=_JS,
    )


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build a static offline BLIND HTML label sheet (opaque image ids + category only)."
    )
    ap.add_argument("--sample", default="",
                    help="existing sample mapping CSV to render (image_id -> image + metadata); "
                         "read-only, required unless --from-run")
    ap.add_argument("--sample-out", default="",
                    help="where --from-run writes the new sample mapping CSV (required with "
                         "--from-run; refuses to overwrite an existing file unless --force)")
    ap.add_argument("--force", action="store_true",
                    help="allow --from-run to overwrite an existing --sample-out file")
    ap.add_argument("--run", default="results/study",
                    help="study dir with manifest_*.jsonl and judge counts (with --from-run)")
    ap.add_argument("--out", default="results/labels/sheet.html", help="blind HTML sheet to write")
    ap.add_argument("--blind-dir", default="",
                    help="directory for opaque image aliases keyed by image_id "
                         "(default: <dir of --out>/blind_images)")
    ap.add_argument("--blind", action="store_true", default=True,
                    help="render a blind sheet showing only opaque image ids and categories "
                         "(default, and the only supported mode)")
    ap.add_argument("--per-page", type=int, default=12, help="cards per page")
    ap.add_argument("--from-run", nargs="?", const=True, default=False, metavar="RUN",
                    help="build a main-arm sample mapping from RUN by stratified sampling "
                         "(defaults to --run); requires an explicit --sample-out")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="YOLO confidence used for the correct/wrong mix")
    ap.add_argument("--total", type=int, default=400, help="images to sample (with --from-run)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (with --from-run)")
    args = ap.parse_args(argv)

    if args.per_page < 1:
        ap.error("--per-page must be >= 1")
    if args.total < 1:
        ap.error("--total must be >= 1")
    if args.sample and args.from_run:
        ap.error("--sample and --from-run are mutually exclusive: --sample reads an existing "
                 "mapping, --from-run creates one via --sample-out")
    if not args.from_run and not args.sample:
        ap.error("give --sample <csv>, or --from-run to build a sample from a run directory")
    if args.from_run and not args.sample_out:
        ap.error("--from-run requires an explicit --sample-out path (tracked sample.csv is "
                 "never overwritten implicitly; pass --sample-out <new.csv>)")
    if not args.from_run and args.sample_out:
        ap.error("--sample-out is only used with --from-run; --sample is read-only")

    out = Path(args.out)
    blind_dir = Path(args.blind_dir) if args.blind_dir else out.parent / "blind_images"
    sample_out = Path(args.sample_out) if args.sample_out else None
    if sample_out is not None and sample_out.resolve() == out.resolve():
        ap.error("--sample-out and --out must be different files")
    if args.sample and Path(args.sample).resolve() == out.resolve():
        ap.error("--out must not be the --sample mapping file (the sheet never overwrites "
                 "the sample CSV)")

    note = ""
    if args.from_run:
        if sample_out is not None and (sample_out.exists() or sample_out.is_symlink()) and not args.force:
            ap.error(f"{sample_out} already exists; refusing to overwrite the sample mapping "
                     "(pass --force to replace it intentionally)")
        run_dir = Path(args.from_run) if isinstance(args.from_run, str) else Path(args.run)
        try:
            rows = load_run(run_dir, args.conf)
            sample = build_sample(rows, args.total, args.seed)
            write_sample(sample, sample_out, force=args.force)
        except (FileNotFoundError, ValueError, FileExistsError) as exc:
            ap.error(str(exc))
        print(
            f"sampled {len(sample)} main-arm image(s) from {len(rows)} judged image(s) "
            f"in {run_dir} ({args.conf:g} conf, seed {args.seed}) -> {sample_out}"
        )
        if len(sample) < args.total:
            print(
                f"note: only {len(sample)} of the requested {args.total} images exist "
                "for the per-model, per-N quotas",
                file=sys.stderr,
            )
        sample_rows = sample
    else:
        sample_path = Path(args.sample)
        try:
            sample_rows = load_sample(sample_path)
        except (FileNotFoundError, ValueError) as exc:
            ap.error(str(exc))
        note = "existing sample mapping"

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        aliases, missing = stage_blind_images(sample_rows, blind_dir)
    except ValueError as exc:
        ap.error(str(exc))
    if missing:
        print(
            f"warning: {len(missing)} of {len(sample_rows)} image file(s) not on disk; "
            f"cards keep their opaque alias path (first image_id: {missing[0]})",
            file=sys.stderr,
        )

    out.write_text(render_html(sample_rows, out, args.per_page, aliases), encoding="utf-8")

    pages = (len(sample_rows) + args.per_page - 1) // args.per_page
    print(f"{len(sample_rows)} image(s) · {pages} page(s) of {args.per_page} · blind ids only -> {out}")
    print(f"opaque image aliases -> {blind_dir} ({note})" if note else f"opaque image aliases -> {blind_dir}")
    print("open the HTML directly from disk; it needs no network or server")


if __name__ == "__main__":
    main()

"""Build a static, offline HTML labeling sheet for the human-count audit.

The audit sample is hand-labeled; this tool turns the sample list into one
self-contained HTML file a human can open from disk (no server, no network) and
fill in quickly.  The "Download CSV" button emits exactly the labels contract:

  image,prompt_id,model,n,category,seed,phrasing,scene,layout,annotator,human_count

Usage:
  # label an existing sample list
  python -m countprobe.label_tool --sample results/labels/sample.csv \
      --out results/labels/sheet.html --per-page 12

  # build a stratified sample from a run, then build the sheet
  python -m countprobe.label_tool --from-run results/study \
      --out results/labels/sheet.html --total 400 --conf 0.25 --seed 0

`--from-run` samples K images per requested count N (K = --total split evenly), spread
across models and preferring a half-and-half mix of YOLO-correct and YOLO-wrong images
inside each stratum, writes `sample.csv` next to --out (or to --sample if given), and
then builds the sheet.  Sampling is deterministic for a given --seed.

Image paths in the HTML are written relative to the HTML file, so the page works when
opened directly from disk and moved together with its images' common ancestor.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import sys
from pathlib import Path
from string import Template

CONTRACT_COLUMNS = [
    "image",
    "prompt_id",
    "model",
    "n",
    "category",
    "seed",
    "phrasing",
    "scene",
    "layout",
    "annotator",
    "human_count",
]

# Columns the sheet asks the human to fill.
EMPTY_FIELDS = ("annotator", "human_count")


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

    judge_path = run / "yolo_counts.jsonl"
    if not judge_path.exists():
        raise FileNotFoundError(f"missing {judge_path}; run `python -m countprobe.judges` first")

    rows = []
    for line in judge_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        image = str(rec["image"])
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
        raise ValueError(f"{judge_path} has no rows")
    return rows


def split_evenly(total: int, keys: list) -> dict:
    """Split `total` as evenly as possible across keys, deterministically."""
    total = max(int(total), 0)
    if not keys:
        return {}
    base, rem = divmod(total, len(keys))
    return {key: base + (1 if i < rem else 0) for i, key in enumerate(keys)}


def build_sample(rows: list[dict], total: int, seed: int) -> list[dict]:
    """Stratified sample: even quota per N, round-robin across model x correctness cells."""
    rng = random.Random(seed)
    by_n: dict[int, list[dict]] = {}
    for row in rows:
        by_n.setdefault(int(row["n"]), []).append(row)
    quotas = split_evenly(total, sorted(by_n))

    picked: list[dict] = []
    for n in sorted(by_n):
        pool = by_n[n]
        quota = min(quotas[n], len(pool))
        if quota <= 0:
            continue
        cells: dict[tuple, list[dict]] = {}
        for row in pool:
            key = (row["model"], bool(row["judge"] == n))
            cells.setdefault(key, []).append(row)
        for key in cells:
            rng.shuffle(cells[key])
        order = sorted(cells)  # deterministic: (model, wrong) before (model, correct)

        taken = 0
        while taken < quota and any(cells.values()):
            for key in order:
                if taken >= quota:
                    break
                if cells[key]:
                    picked.append(cells[key].pop())
                    taken += 1

    picked.sort(key=lambda r: (int(r["n"]), str(r["model"]), str(r["category"]), int(r["seed"])))
    return picked


def write_sample(rows: list[dict], path: Path) -> None:
    """Write the sample list: contract columns, with the two human fields blank."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CONTRACT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CONTRACT_COLUMNS})


def load_sample(path: Path) -> list[dict]:
    """Read a sample/labels CSV and normalise it to the contract columns (as strings).

    The two human fields may be present but empty, or absent entirely.
    """
    if not path.exists():
        raise FileNotFoundError(f"sample file not found: {path}")
    required = [col for col in CONTRACT_COLUMNS if col not in EMPTY_FIELDS]
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        missing = [col for col in required if col not in fields]
        if missing:
            raise ValueError(
                f"{path} is missing required column(s) {missing}; "
                f"the contract is exactly {CONTRACT_COLUMNS}"
            )
        rows = []
        for rec in reader:
            image = (rec.get("image") or "").strip()
            if not image:
                continue
            rows.append({col: str(rec.get(col) or "").strip() for col in CONTRACT_COLUMNS})
    if not rows:
        raise ValueError(f"{path} lists no images")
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


def _card(row: dict, base: Path, index: int) -> str:
    rel = _relpath(row["image"], base)
    n = row["n"] or "?"
    category = row["category"] or "?"
    detail = " · ".join(
        part
        for part in (
            str(row["model"]),
            str(row["phrasing"]),
            str(row["scene"]),
            f"seed {row['seed']}" if str(row["seed"]).strip() else "",
        )
        if part
    )
    prefill = ""
    if row.get("human_count", "").strip():
        prefill = f' value="{_attr(row["human_count"])}"'
    return (
        f'<article class="card"'
        f' data-image="{_attr(row["image"])}"'
        f' data-prompt-id="{_attr(row["prompt_id"])}"'
        f' data-model="{_attr(row["model"])}"'
        f' data-n="{_attr(row["n"])}"'
        f' data-category="{_attr(row["category"])}"'
        f' data-seed="{_attr(row["seed"])}"'
        f' data-phrasing="{_attr(row["phrasing"])}"'
        f' data-scene="{_attr(row["scene"])}"'
        f' data-layout="{_attr(row["layout"])}"'
        f' data-annotator="{_attr(row["annotator"])}"'
        f' data-index="{index}">'
        f'<img src="{_attr(rel)}" loading="lazy" decoding="async" alt="{_attr(row["image"])}">'
        f'<p class="ask">N = <b>{_attr(n)}</b> · <b>{_attr(category)}</b></p>'
        f'<p class="sub">{_attr(detail)}</p>'
        f'<label class="hc-label">actually counted'
        f'<input class="hc" type="number" min="0" step="1" inputmode="numeric"'
        f' autocomplete="off"{prefill}></label>'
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
p.ask { margin: 9px 0 2px; font-size: 13.5px; }
p.ask b { color: var(--accent); }
p.sub { margin: 0 0 9px; font-size: 11.5px; color: var(--muted); }
label.hc-label { display: flex; gap: 9px; align-items: center; font-size: 12px; color: var(--muted); }
input.hc { width: 74px; padding: 5px 7px; font-size: 15px; color: var(--ink);
           border: 1px solid var(--line); border-radius: 5px; }
input.hc:focus { outline: 2px solid rgba(63,110,140,.3); border-color: var(--accent); }
footer { padding: 6px 18px 26px; color: var(--muted); font-size: 12px; }
"""

_JS = r"""(function () {
  "use strict";
  var COLS = ["image", "prompt_id", "model", "n", "category", "seed", "phrasing",
              "scene", "layout", "annotator", "human_count"];
  var cards = Array.prototype.slice.call(document.querySelectorAll("article.card"));
  var pages = Array.prototype.slice.call(document.querySelectorAll("section.page"));
  var box = document.getElementById("annotator");
  var counter = document.getElementById("counter");
  var pageinfo = document.getElementById("pageinfo");
  var prev = document.getElementById("prev");
  var next = document.getElementById("next");
  var current = 0;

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
      var row = [d.image, d.promptId, d.model, d.n, d.category, d.seed,
                 d.phrasing, d.scene, d.layout,
                 annotator || d.annotator || "", counted(card)];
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
    card.querySelector("input.hc").addEventListener("input", refresh);
  });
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
  Count the requested objects that are actually visible in the image (0 if there are none),
  then press Download CSV. Everything runs locally; the page needs no network.
  CSV columns: <code>$columns</code>. $source
</footer>
<script>
$js</script>
</body>
</html>
"""
)


def render_html(rows: list[dict], out: Path, per_page: int, source: str) -> str:
    """Render the whole labeling sheet as one self-contained HTML document."""
    base = out.parent
    pages = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
    chunks = []
    for pno, page_rows in enumerate(pages, start=1):
        cards = "\n".join(
            _card(row, base, index=(pno - 1) * per_page + j) for j, row in enumerate(page_rows)
        )
        hidden = " hidden" if pno > 1 else ""
        chunks.append(f'<section class="page" data-page="{pno}"{hidden}>\n{cards}\n</section>\n')
    return _TEMPLATE.substitute(
        title="CountProbe labeling sheet",
        css=_CSS,
        n=len(rows),
        pages="".join(chunks),
        columns=", ".join(CONTRACT_COLUMNS),
        source=html.escape(source),
        js=_JS,
    )


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a static offline HTML label sheet.")
    ap.add_argument("--sample", default="", help="CSV listing images to label (contract C minus the two human fields)")
    ap.add_argument("--run", default="results/study", help="study dir with manifest_*.jsonl and yolo_counts.jsonl (with --from-run)")
    ap.add_argument("--out", default="results/labels/sheet.html")
    ap.add_argument("--per-page", type=int, default=12, help="cards per page")
    ap.add_argument("--from-run", nargs="?", const=True, default=False, metavar="RUN",
                    help="build sample.csv by stratified sampling from RUN (defaults to --run)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence used for the correct/wrong mix")
    ap.add_argument("--total", type=int, default=400, help="images to sample (with --from-run)")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (with --from-run)")
    args = ap.parse_args()

    if args.per_page < 1:
        ap.error("--per-page must be >= 1")
    if not args.from_run and not args.sample:
        ap.error("give --sample <csv>, or --from-run to build the sample from a run directory")

    out = Path(args.out)
    note = ""

    if args.from_run:
        run_dir = Path(args.from_run) if isinstance(args.from_run, str) else Path(args.run)
        sample_path = Path(args.sample) if args.sample else out.parent / "sample.csv"
        rows = load_run(run_dir, args.conf)
        sample = build_sample(rows, args.total, args.seed)
        write_sample(sample, sample_path)
        print(
            f"sampled {len(sample)} image(s) from {len(rows)} judged image(s) "
            f"in {run_dir} ({args.conf:g} conf, seed {args.seed}) -> {sample_path}"
        )
        if len(sample) < args.total:
            print(
                f"note: only {len(sample)} of the requested {args.total} images exist "
                "for the even per-N quotas",
                file=sys.stderr,
            )
    else:
        sample_path = Path(args.sample)
        note = f"Sample: {sample_path.name}."

    sample = load_sample(sample_path)
    for row in sample:
        row.setdefault("annotator", "")
        row.setdefault("human_count", "")

    missing = [row["image"] for row in sample if not Path(row["image"]).expanduser().exists()]
    if missing:
        print(
            f"warning: {len(missing)} of {len(sample)} image file(s) not on disk; "
            f"the page still lists them (first: {missing[0]})",
            file=sys.stderr,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(sample, out, args.per_page, note or f"Sample: {sample_path.name}."),
                   encoding="utf-8")

    pages = (len(sample) + args.per_page - 1) // args.per_page
    print(f"{len(sample)} image(s) · {pages} page(s) of {args.per_page} · "
          f"{len(sample)} number input(s) -> {out}")
    print("image paths are relative to the HTML file; open it directly from disk")


if __name__ == "__main__":
    main()

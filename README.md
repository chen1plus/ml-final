# Prompt or Dice Roll? — Decomposing object-count failures in text-to-image models

I2ML 2026 Term Project (Investigation Track), Team 22:
王品媛、黃羿慈、陳弈嘉、謝承軒.

**Question.** When a text-to-image model draws the wrong number of objects, is the failure
a property of the *prompt* or of the *seed*? Existing benchmarks report one accuracy per
prompt, which cannot tell those apart. We sample the same prompt with sixteen seeds and
measure the distribution instead of the score.

| Deliverable | Where |
|---|---|
| Final proposal, as presented | [`assets/proposal_talk_v2.pptx`](assets/proposal_talk_v2.pptx) (verbatim, sha256 `b8a22eb3…`) |
| Slide-by-slide talk script | [`docs/proposal_talk.md`](docs/proposal_talk.md) |
| Final report | [`docs/final_report.md`](docs/final_report.md) |
| Final talk | [`assets/final_talk.pptx`](assets/final_talk.pptx) |
| TA feedback and what changed | [`docs/ta_feedback.md`](docs/ta_feedback.md) |
| Deviations from the proposal | [`docs/deviations.md`](docs/deviations.md) |
| Literature and gap | [`docs/literature_review.md`](docs/literature_review.md) |
| Feasibility memo | [`docs/pilot_study.md`](docs/pilot_study.md) |
| 3-minute proposal script (11/03) | [`docs/presentation_3min.md`](docs/presentation_3min.md) |

## Design in one table

| Arm | Prompts | Seeds | Images (SD1.5) | Answers |
|---|---|---|---|---|
| `main` | 10 categories × 7 counts (2,3,4,5,6,8,10), numeral, white table | 16 | 1,120 | RQ1–RQ3 |
| `phrasing` | the same categories and counts {4,8} × 4 extra templates | 8 | 640 | RQ4 |
| `scene` | × 2 extra scenes (cluttered table, realistic location) | 8 | 320 | RQ4 |
| `layout` | "arranged in a single row" | 8 | 160 | RQ4 |

SD1.5 at 512 px covers all four arms; SDXL at 768 px covers the main arm at k = 8
(560 images). 2,800 images in total, generated on one RTX 4060 Laptop.

Five templates (numeral, word, explicit, collection, casual) and three scenes (white
table, cluttered table, category-specific realistic location) are the direct response to
the mid-course TA comment; so is the 400-image hand-counted calibration of the YOLO
counter, stratified by requested count.

## What was measured

- **RQ1 response curve:** slope of E[count] on N, cluster bootstrap over prompts.
- **RQ2 variance decomposition:** ICC(1) of the count within prompt, per requested count.
- **RQ3 reachability:** prompts that never succeed in 16 seeds (with the rule-of-three
  bound), success@k, and a held-out 8/8 seed split so resampling is not scored on the
  seeds that defined reachability.
- **RQ4 interventions:** paired contrasts for phrasing, scene and layout, plus
  images-per-success for each remedy.
- **The instrument:** 400 hand counts blind to N, detector agreement, bias and κ by
  requested count, and a sensitivity re-analysis of the N-trend.

## Reproducing

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch torchvision diffusers transformers \
    accelerate safetensors ultralytics pillow pandas matplotlib numpy scipy statsmodels python-pptx
source scripts/_env.sh                     # repo-local caches (HF_HOME, UV_CACHE_DIR, TMPDIR)

python scripts/download_models.py          # SD1.5 + SDXL weights, ~10 GB, into .cache/
bash scripts/run_study.sh                  # generate -> judge -> analyse (~4 h on one 8 GB card)

python -m countprobe.label_tool --from-run results/study \
    --out results/labels/sheet.html --total 400      # sheets for a human annotator
python -m countprobe.analyze_reliability --run results/study --conf 0.25 --labels results/labels/labels.csv
python -m countprobe.analyze_interventions --run results/study --conf 0.25
python -m countprobe.audit --labels results/labels/labels.csv \
    --judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit
python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
```

Manifests, detector counts, labels and figures are versioned; the 2,800 PNGs are not
(`results/<run>/images/`), and `.cache/` holds the weights.

## Code

```
countprobe/
  prompts.py              5 templates × 3 scenes × layout, deterministic per-prompt seeds
  design.py               the four arms and their seed budgets
  generate.py             SD1.5 / SDXL, restartable, shardable, arm-aware
  judges.py               YOLO11x; one detection pass -> counts at every threshold
  analyze.py              exact-match, signed bias, p(k̂|N)
  analyze_reliability.py  response curve, ICC, reachability, held-out success@k
  analyze_interventions.py paired contrasts and the images-per-success decision rule
  audit.py                detector vs hand counts, stratified by N, sensitivity analysis
  label_tool.py           offline HTML labeling sheet + stratified sampler
  contact_sheet.py        quick contact sheets
scripts/
  run_study.sh            the whole pipeline, restartable per step
  chain_finish.sh         judge -> SDXL -> judge -> analyses, unattended
  download_models.py      prefetch the two checkpoints
  make_label_sample.py    stratified audit sample
  make_label_sheets.py    blind contact sheets (the sheet hides N)
  assemble_labels.py      raw counts -> labels.csv without column mismatches
  make_deck.py            builds assets/final_talk.pptx from the analysis outputs
```

## Honest constraints

- One RTX 4060 Laptop (8 GB). SDXL is a cross-model check on the main arm only.
- 400 labels come from a single annotator, blind to N. There is no inter-human κ;
  `label_tool.py` exists so a second human pass can be added without touching the analysis.
- Absolute accuracies are not comparable to published counting tables: different sampler,
  step count and prompt distribution. Every claim in the report is a within-run contrast.

# Prompt or Dice Roll? — Decomposing object-count failures in text-to-image models

I2ML 2026 Term Project (Investigation Track), Team 22:
王品媛、黃羿慈、陳弈嘉、謝承軒.

**Question.** When a text-to-image model draws the wrong number of objects, is the failure
a property of the *prompt* or of the *seed*? Existing benchmarks report one aggregate
accuracy per prompt — T2ICountBench, for example, samples four images per prompt and
counts a prompt as correct when at least one of the four is exact (a lenient success@4),
not one image's exact accuracy — which cannot tell those apart. We sample the same prompt
with sixteen seeds (eight on SDXL) and measure the distribution instead of the score.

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

Five templates (numeral, word, explicit, collection, casual) and three scenes (plain
table, cluttered table, category-specific realistic location) are the direct response to
the mid-course TA comment; so is the 400-image human-label audit of the YOLO counter,
stratified by requested count. The layout arm uses a single row, not the grid named in the
proposal, so a grid was not tested (`docs/deviations.md` D8).

## What came out

- **The model reads the number (RQ1).** On the full main-arm YOLO counts (1,120 SD1.5 +
  560 SDXL images), the slope of E[count] on N is 0.89 [0.70, 1.10] on SD1.5 and 1.28
  [1.06, 1.53] on SDXL. H1 as
  stated (sublinear growth that saturates, slope well below 1) is not supported; SDXL
  overshoots. The 400 human labels tell a heavier high-N story: on the labelled
  subset the human-label slopes are 1.24 [0.89, 1.73] on SD1.5 and 1.52 [1.16, 2.00] on
  SDXL, against detector subset slopes of 0.93 [0.67, 1.20] and 1.24 [1.00, 1.51]; the
  paired label-minus-detector slope differences are +0.31 [0.03, 0.68] and +0.28
  [0.06, 0.58]. At N = 10 on the labelled subset the human means are 11.66 (SD1.5)
  and 14.69 (SDXL) against detector means of 8.76 and 12.10. The SD1.5 reference slope
  interval includes 1, so we do not claim a universal "within 1.3 objects" or
  slope-below-1 story.
- **The failure is dispersion (RQ2/RQ3).** Exact-count accuracy falls 0.61 -> 0.09 on
  SD1.5 and 0.74 -> 0.12 on SDXL as N grows from 2 to 10. On SD1.5's detector counts at
  N = 10 the mean image is 1.3 objects below the request (8.71 vs 10) while only 9% of
  images are exact. Within a requested count the ICC is 0.03-0.33 on SD1.5 (pooled 0.49
  [0.40, 0.57]); the SD1.5 per-N ICC intervals exclude 0 at N = 5, 6, 8 and 10, while
  every SDXL per-N ICC interval includes 0 (pooled 0.42 [0.28, 0.57]). The
  stable-wrong-mode share is 4.3% on SD1.5 and 12.9% on SDXL.
- **Reachability and the held-out check (RQ3).** 0.914 [0.825, 0.960] of SD1.5 prompts
  succeed at least once in 16 seeds; 0.829 [0.724, 0.899] of SDXL prompts succeed at
  least once in 8. At the matched budget of k = 8 both models are 0.829 [0.724, 0.899]
  (SD1.5's first 8 seeds); SD1.5's average over all 8-seed subsets is 0.783 [0.712,
  0.848], so SDXL is not worse at equal seed budget. A 0/16 prompt has an exact one-sided
  95% Clopper-Pearson upper bound of 17.1% on its per-seed success probability, and a
  0/8 prompt 31.2%; the rule of three (19% / 37%) is not used. The stopping heuristic for
  retrying uses that 0/16 bound: a prompt with no success in 16 tries is not retried
  indefinitely, with 17.1% as its per-seed upper bound (31.2% for 0/8). Held-out success@k is
  scored on the untouched last 8 seeds of each SD1.5 prompt (SDXL has only 8 seeds, so it
  has no split): success@8 is 1.000 at N = 2, 0.800 at N = 4, 0.600 at N = 6, 0.400 at
  N = 8 and 0.500 at N = 10; success@4 is 0.967 at N = 2, 0.200 at N = 8 and 0.279 at
  N = 10. The last-8-seed outcomes are still observed, so this is a split-sample check,
  not a prospective forecast.
- **Resampling has a price list, and the remedy evidence is exploratory.** SD1.5 images
  per success are 1.6 at N = 2, 3.3 at N = 4, 6.2 at N = 6, 10.7 at N = 8 and 11.4 at
  N = 10. Prompt-side remedies were run only on SD1.5 at N = 4 and N = 8, using YOLO
  counts, and all contrasts are exploratory (no multiplicity correction). Under a
  post-hoc 2x policy heuristic (not pre-registered) no alternative is recommended over
  retrying; alternatives can nevertheless be slightly cheaper per success — at N = 4
  retry is 0.300 exact / 3.3 images and cluttered is 0.3125 / 3.2; at N = 8 retry is
  0.09375 / 10.7 and word or realistic are 0.125 / 8.0 — but they stay below 2x, so the
  heuristic keeps retry. This does not mean retry is free. No pooled level or per-N cell
  meets the post-hoc joint effectiveness rule (both exact-rate and mean-count 95%
  intervals exclude 0) at the primary threshold 0.25. Casual phrasing's pooled exact-rate
  interval at 0.25 includes 0 ([-0.103, 0.000]); it meets the joint rule at 0.15 but not
  at 0.25 or 0.5, so it is not robust. Individual per-N contrasts are
  detectable in one metric: "exactly N" adds about 1.8 objects at N = 8 without improving
  accuracy, clutter removes about 2.6 at N = 8, and the row hint lowers N = 8 exactness
  by about 8 percentage points; all are exploratory.
- **The detector drifts and the accuracy trend survives; the response curve is
  detector-dependent (TA-1).** The 400 labels are human counts from one annotator, blind
  to N, main arm only; there is no second human annotator and no inter-human kappa, so
  the proposal's two-annotator/kappa >= 0.6/adjudication criterion is only partly met. An
  earlier AI label set on the same images is kept for comparison (human vs AI exact
  agreement 0.57, quadratic-weighted kappa 0.92). YOLO exact agreement with the human
  labels is 0.56 [0.51, 0.61]; mean signed bias grows from -0.11 objects at N = 2 to
  -2.74 at N = 10 (MAE 0.29 -> 3.33); detector-human Cohen's kappa is 0.61 [0.52, 0.69]
  and quadratic-weighted kappa 0.74 [0.62, 0.87]. The exact-accuracy N-trend has the same
  direction and an indistinguishable slope under both instruments: judge -0.0605
  [-0.0765, -0.0426] vs human -0.0615 [-0.0756, -0.0461], difference +0.0009
  [-0.0129, 0.0163] (includes 0). The response curve is detector-dependent: human slopes
  1.24/1.52 against detector subset slopes 0.93/1.24 (full main-arm detector 0.89/1.28),
  paired differences +0.31/+0.28 with intervals excluding 0 at 0.25 and 0.5. At 0.15 the
  response-curve difference interval includes 0 (+0.165 [-0.068, 0.434] on SD1.5, +0.155
  [-0.006, 0.374] on SDXL), so the distortion is
  robust at 0.25/0.5 but not at 0.15. Reliability and accuracy conclusions keep their
  direction at 0.15/0.25/0.5. The primary threshold 0.25 was chosen for the reported
  analyses, but it was not pre-registered (the proposal only promised two thresholds; see
  `docs/deviations.md` D5). The labels cover the main arm only: 200 SD1.5 + 200 SDXL,
  28-29 per N per model (56-58 pooled per N), deterministic lowest 2-3 seeds per prompt,
  not correctness-enriched and not the whole bank; they cannot validate RQ4, ICC or
  reachability.
- **Third model, FLUX.1-schnell (added after the final talk, at the TA's suggestion).**
  Main arm only, the same 70 prompts and seeds as SDXL (k = 8, 560 images), run on a
  Kaggle T4 with the transformer and T5-XXL in 4-bit NF4 (`notebooks/kaggle_flux.ipynb`),
  plus 100 blind human labels. YOLO slope 0.97 [0.85, 1.09]; label slope on the audited
  subset 1.07 [0.87, 1.28], and the label-minus-detector difference +0.08 [-0.04, 0.23]
  includes 0. Overall exact rate at k = 8 is 0.41 (YOLO) / 0.43 (labels) against 0.28 /
  0.28 on SD1.5 and 0.31 / 0.30 on SDXL, but still 14-36% at N >= 6. Seed remains the
  largest error share (~62%), every prompt is reachable in 8 seeds at N = 10, and the
  per-N ICC is higher (0.23-0.65); part of FLUX's object effect is YOLO misreading
  bunched bananas, stacked books and crowded cars (`docs/final_report.md` sections 3.4
  and 4.4).

## What was measured

- **RQ1 response curve:** OLS slope of the prompt-mean count on N, with a prompt-cluster
  bootstrap (2,000 resamples). We report it for the full main-arm YOLO counts and compare
  the human labels with the detector on the same labelled images; the negative-binomial
  mixed model sketched in the proposal was not fitted (see `docs/deviations.md` D7).
- **RQ2 variance decomposition:** ICC(1) of the count within prompt, per requested count
  and pooled, with prompt-cluster bootstrap intervals.
- **RQ3 reachability:** prompts never exact within their sampled seeds (0/16 on SD1.5,
  0/8 on SDXL), with exact one-sided 95% Clopper-Pearson bounds (17.1% / 31.2%),
  sampled-k success@k, matched-k = 8 reachability (first 8 seeds for both models, plus
  SD1.5's all-8-subset average), held-out success@k on the untouched last 8 seeds (SD1.5
  only), and images per success.
- **RQ4 interventions:** paired contrasts for phrasing, scene and layout (SD1.5, N = 4/8
  only), pooled and per N, on exact rate and mean count, plus a post-hoc 2x decision
  rule and post-hoc joint effectiveness rule.
- **The instrument:** 400 human labels from one annotator (200 per model, main arm only,
  deterministic lowest seeds; earlier AI labels kept for comparison), detector agreement,
  bias, MAE and kappa by requested count, a response-curve comparison, a sensitivity re-analysis of the accuracy trend, a crude
  first-order bias correction, and threshold sensitivity at 0.15/0.25/0.5.

## Reproducing

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source scripts/_env.sh                     # repo-local caches; puts .venv/bin on PATH

python scripts/download_models.py          # SD1.5 + SDXL weights into .cache/
bash scripts/run_study.sh                  # generate -> judge -> analyses
```

`source scripts/_env.sh` exports repo-local `HF_HOME`, `UV_CACHE_DIR` and `TMPDIR` and
puts `.venv/bin` on `PATH`, so the `python` commands below work after it is sourced.

Label workflow (the committed 400 human labels, the earlier AI labels and their raw files
are already in `results/labels/`):

```bash
# Wait for a model's main arm, judge it, build its 200-image main-only
# sample and blind sheets (SD1.5 waits for 1,120 images; SDXL for 560):
bash scripts/prepare_labels.sh                 # SD1.5
MODEL=sdxl bash scripts/prepare_labels.sh      # SDXL

# Blind sheets for counting by hand (image id + category only, never N):
python scripts/make_blind_sheets.py --sample results/labels/sample.csv \
    --images results/study/images --out results/labels/sheets

# Rebuild the committed human labels (the audit reference):
python -m scripts.assemble_labels --raw results/labels/raw_H.csv \
    --sample results/labels/sample.csv --annotator H --out results/labels/labels_human.csv

# Rebuild the earlier AI labels (comparison only) from their paired per-model sample
# mappings (image_id is unique only inside one sample file):
python -m scripts.assemble_labels \
    --raw results/labels/raw_A.csv --sample results/labels/sample_sd15.csv \
    --raw results/labels/raw_B.csv --sample results/labels/sample_sdxl.csv \
    --annotator A --out results/labels/labels.csv

# Render the blind sheet for the committed combined sample (read-only mapping):
python -m countprobe.label_tool --sample results/labels/sample.csv \
    --out results/labels/sheet.html

# Or build a new main-arm sample and blind sheet with label_tool's own sampler
# (the mapping is written explicitly; existing sample files are not overwritten):
python -m countprobe.label_tool --from-run results/study \
    --sample-out results/labels/sample_blind.csv --out results/labels/sheet.html \
    --total 400 --conf 0.25 --seed 0
```

An annotator downloads the sheet's CSV (`image_id,annotator,human_count`); join each raw
file to the sample it was labelled from with
`python -m scripts.assemble_labels --raw <raw>.csv --sample <sample>.csv` (repeat both
flags for multiple files; the committed two-model command above is the worked example).

Analyses, deck and tests:

```bash
python -m countprobe.analyze_reliability --run results/study --conf 0.25 \
    --labels results/labels/labels_human.csv
python -m countprobe.analyze_interventions --run results/study --conf 0.25
python -m countprobe.audit --labels results/labels/labels_human.csv \
    --judge results/study/yolo_sd15.jsonl,results/study/yolo_sdxl.jsonl \
    --conf 0.25 --out results/study/audit
python scripts/threshold_sensitivity.py       # defaults to labels_human.csv
python scripts/compare_annotators.py          # human vs AI labels -> audit/human_vs_ai.json
python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
python -m scripts.make_deck --run results/study --lang zh --out assets/final_talk_zh.pptx
python -m unittest discover -s tests -p 'test_*.py'   # on Windows: PYTHONUTF8=1

# FLUX.1-schnell: generate + judge on Kaggle (notebooks/kaggle_flux.ipynb, needs an
# HF_TOKEN secret because the checkpoint is gated), copy manifest_flux.jsonl,
# yolo_flux.jsonl and run_flux.json into results/study/, then:
cat results/study/yolo_sd15.jsonl results/study/yolo_sdxl.jsonl results/study/yolo_flux.jsonl \
    > results/study/yolo_counts.jsonl
python -m scripts.assemble_labels --raw results/labels/raw_flux.csv \
    --sample results/labels/sample_flux.csv --annotator H --out results/labels/labels_flux.csv
python -m countprobe.audit --labels results/labels/labels_flux.csv \
    --judge results/study/yolo_flux.jsonl --conf 0.25 --out results/study/audit_flux
python -m scripts.flux_summary --run results/study --out results/study/flux
```

Manifests, detector counts, human and AI labels and sample mappings, analysis outputs and
figures are versioned. The 2,800 PNGs (`results/study/images/`) are not; `.cache/` holds
the Hugging Face weights and caches, and `yolo11x.pt` is downloaded separately. Blind
label-sheet aliases (`results/labels/blind_images/`) and generated `sheet*.html` are
regenerated and git-ignored. `label_tool.py` copies images to opaque aliases keyed by
`image_id`, so the sheet does not expose original filenames, N, model, phrasing, scene,
seed or prompt id. All analysis numbers come from the JSON/CSV artifacts written by the
scripts above; `scripts/fill_report.py` is only a helper for inserting some of them into
the report, and the report prose and tables were manually checked rather than claimed to
be fully auto-generated.

## Code and artifacts

```
countprobe/
  prompts.py              5 templates × 3 scenes × layout, deterministic per-prompt seeds
  design.py               the four arms and their seed budgets
  generate.py             SD1.5 / SDXL / FLUX.1-schnell (NF4), restartable, shardable
  judges.py               YOLO11x; one detection pass -> counts at every threshold
  analyze.py              exact-match, signed bias, p(k̂|N)
  analyze_reliability.py  response curve, ICC, reachability, matched-k, held-out success@k
  analyze_interventions.py paired contrasts, post-hoc joint rule and 2x decision table
  audit.py                detector vs human reference labels, response-curve comparison,
                          accuracy-trend sensitivity and bias correction
  label_tool.py           blind offline HTML labeling sheet + main-arm sampler
  contact_sheet.py        quick contact sheets
scripts/
  run_study.sh            the whole pipeline, restartable per step
  chain_finish.sh         judge -> SDXL -> judge -> analyses, unattended
  download_models.py      prefetch the two checkpoints
  prepare_labels.sh       wait for a model's main arm, judge, sample and build sheets
  make_label_sample.py    committed audit sample (main-only, deterministic lowest seeds)
  make_label_sheets.py    blind contact sheets (hide N)
  make_blind_sheets.py    blind 3x3 sheets used for the human labels (id + category only)
  compare_annotators.py   human vs earlier AI labels -> results/study/audit/human_vs_ai.json
  assemble_labels.py      paired raw/sample -> labels.csv without column mismatches
  threshold_sensitivity.py  reliability/audit/intervention re-analysis at conf .15/.25/.5
  make_deck.py            builds assets/final_talk.pptx from the analysis outputs
  fill_report.py          copies figures into docs/figures and checks report links
  flux_summary.py         three-model k = 8 tables and the FLUX audit by object
notebooks/
  kaggle_flux.ipynb       FLUX.1-schnell generation + YOLO counting on a Kaggle T4
tests/
  test_reliability.py, test_audit.py, test_labeling.py
results/study/
  reliability/            reliability.json, reliability_summary.csv, heldout_success.csv,
                          reachability_matched.csv, icc_by_n.csv + figures
  audit/                  audit.json, audit_by_n.csv, audit_by_category.csv,
                          response_curve_by_n.csv, human_vs_ai.json + figures
  interventions/          interventions.json, interventions_by_arm.csv, decision_rule.md
                          + figures
  audit_flux/             the 100-label FLUX audit (same files as audit/)
  flux/                   flux_summary.json + three-model comparison CSVs
  threshold_sensitivity.json
  manifest_*.jsonl, yolo_*.jsonl, run_flux.json
results/labels/
  sample.csv, sample_sd15.csv, sample_sdxl.csv
  raw_H.csv, labels_human.csv       human labels (audit reference)
  raw_A.csv, raw_B.csv, labels.csv  earlier AI labels (comparison only)
  sample_flux.csv, raw_flux.csv, labels_flux.csv  100 FLUX human labels
```

## Honest constraints

- One RTX 4060 Laptop (8 GB). SDXL is a cross-model check on the main arm only, at k = 8.
- The 400 audit labels are **human counts from one annotator** blind to N. There is no
  second human annotator, no inter-human kappa and no adjudication, so the proposal's
  criterion of at least 400 human labels with two annotators, kappa >= 0.6 and documented
  adjudication is only **partly met**. An earlier AI label set on the same images is kept
  for comparison, not as a second rater. The reported kappa is detector-human agreement,
  not inter-annotator agreement. The labels are main-arm
  only (200 SD1.5 + 200 SDXL, 28-29 per N per model, 56-58 pooled per N), drawn as the
  deterministic lowest 2-3 seeds per prompt, not correctness-enriched and not the whole
  bank, so they cannot validate RQ4, ICC or reachability. `label_tool.py` supports a second
  human pass, but its built-in `--from-run` sampler differs from the committed sample
  (`scripts/make_label_sample.py`; see `docs/deviations.md` D3).
- RQ4 is SD1.5-only and covers only N = 4 and N = 8, using YOLO counts. Cells without
  prompt-side remedies were not tested. The joint effectiveness rule and the 2x decision
  rule are post-hoc heuristics, not pre-registered; no level meets the joint rule at 0.25,
  and casual phrasing's effectiveness at 0.15 does not survive at 0.25/0.5. There is no
  multiplicity correction, and "keep retry" means the heuristic finds no alternative at
  least 2x as good, not that retry is free.
- The primary threshold 0.25 was chosen for the reported analyses but was
  not pre-registered; the proposal promised two thresholds without naming them. At 0.15
  the response-curve detector-label difference interval includes 0, while at 0.25 and 0.5
  it excludes 0; reliability and accuracy conclusions keep their direction across all
  three. Causal wording should reflect the primary threshold choice.
- The held-out success@k check exists only for SD1.5's 16-seed prompts; SDXL has 8 seeds
  total. A 0/16 or 0/8 prompt is a bound, not proof of impossibility (exact one-sided 95%
  Clopper-Pearson 17.1% and 31.2%, not the rule of three).
- Absolute accuracies are not comparable to published counting tables: different sampler,
  step count and prompt distribution. T2ICountBench's 43% figure is a lenient success@4
  (at least one of four images exact), not one-image exact accuracy. Every claim in the
  report is a within-run contrast.
- The detector audit also reports a crude first-order bias correction for unlabelled
  images; it assumes an additive constant per-N bias and is reported only alongside the
  raw rates, never instead of them.

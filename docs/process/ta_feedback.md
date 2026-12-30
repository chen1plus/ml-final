# TA feedback on the proposal, and what we changed

**Date:** 2026-12-15
**Provenance:** mid-course TA feedback on the proposal presentation (11/03); transcribed
from the grading sheet, column header "TA". The comments are reproduced verbatim below,
including the TA's own wording and punctuation.

**Status of results (updated 2026-12-15):** the study is done and the corrected numbers
are in `docs/final_report.md`. Both comments are answered there: TA-1 in the
detector-audit section (400 **human labels** from one annotator, blind to N, stratified
by requested count, plus accuracy-trend, response-curve and threshold sensitivity
analyses) and TA-2 in the prompt/scene coverage section (five templates, three scenes and
a layout hint, paired against the reference cell). The audit found that the detector's
bias grows from -0.11 objects at N = 2 to -2.74 at N = 10, while the exact-accuracy trend
has the same direction and an indistinguishable slope under the human labels
(slope difference +0.0009, 95% interval [-0.0129, 0.0163]); the response curve is
detector-dependent (human-label slopes 1.24/1.52 against detector subset slopes
0.93/1.24 and full main-arm 0.89/1.28). The intervention arms show that prompt wording and
scene move the mean count, but no level robustly raises the exact rate and no pooled or
per-N cell meets the joint effectiveness rule at the primary threshold 0.25.
The sections below describe the design and the corrected evidence.

The reference labels are 400 human counts from a single annotator blind to N. There is
no second human annotator, no inter-human kappa and no adjudication, so the proposal's
criterion of at least 400 human labels with two annotators, kappa >= 0.6 and documented
adjudication is only **partly met**. An earlier AI label set on the same images is kept
for comparison (human vs AI exact agreement 0.57, quadratic-weighted kappa 0.92).
The labels cover the main arm only and cannot validate RQ4, ICC or reachability.

---

## The comments, verbatim

> **TA-1.** "I suggest reporting YOLO's counting accuracy on the 400 hand-labeled images
> stratified by object count. As the count increases, objects are more likely to overlap
> or be malformed, so YOLO's error may also increase, which could affect your conclusions
> for higher counts."
>
> **TA-2.** "I think you could try more prompt templates, or even prompts with more
> complex scenes, to more comprehensively measure (or offer recommendations on) how
> prompts affect the number of objects in generated images in real-world use."

*Note on wording.* TA-1's phrase "hand-labeled images" matches what was done: the 400
images were counted by hand by one team member, blind to N (section (b) below). The
proposal's second annotator was not added.

---

## TA-1: the instrument may drift with the count

### (a) What the TA is worried about in our setup

The headline quantities in the proposal (`E[k̂ | N]`, its slope, ICC, reachability,
success@k) are all computed on counts produced by one instrument, YOLO11-x on COCO
classes (`countprobe/judges.py`). If that instrument's error is not flat in N, then a
trend we report in N is partly a trend in the instrument. That matters most exactly where
our argument is strongest: the high-count end, where instances overlap, are partially
occluded, or are malformed, and where a detector can merge two touching apples into one
box or drop a small one. A downward slope in `E[k̂ | N]` would then have two explanations,
the generator ignoring the number and the detector under-counting larger piles, and the
proposal as written cannot tell them apart. The original plan did contain 400 human labels
and did promise kappa and "judge bias by N and clutter" (`docs/process/proposal.md`, section 2.3),
but that is not yet the part the comment asks for: agreement reported per count with
intervals, and the headline N-trend re-measured on a reference that is not the detector,
so that a high-count conclusion can be shown to survive the instrument. One kappa plus a
bias curve does not tell you whether the slope we report is the slope a human annotator
would report.

### (b) The concrete change

**Arm and reference labels.** The audit sample is 400 images: 200 SD1.5 + 200 SDXL,
restricted to the main arm (numeral phrasing, plain table, no layout), with 28-29 images
per requested count N per model (56-58 pooled per N) over the seven counts 2, 3, 4, 5, 6,
8, 10 of `countprobe/prompts.py:COUNTS`. `scripts/make_label_sample.py` builds it by
round-robining over the ten categories within each N and taking the deterministic lowest
2-3 seeds per prompt, then shuffling with seed 0; `scripts/make_label_sheets.py` renders
blind contact sheets showing only image, category and image id, so N is hidden. The
mapping is in `results/labels/sample.csv` (combined), `sample_sd15.csv` and
`sample_sdxl.csv`. The 400 reference counts were made by **one human annotator** blind
to N, on blind sheets from `scripts/make_blind_sheets.py` (raw `raw_H.csv`, assembled
`labels_human.csv`). There is no second human annotator, no adjudication and no
inter-human kappa; the proposal's criterion of at least 400 human labels with two
annotators, kappa >= 0.6 and documented adjudication is **partly met**. An earlier AI
label set on the same images (`labels.csv`) is kept for comparison only. The sample is main-arm only, deterministic lowest seeds, not proportional to
the bank and not correctness-enriched; it therefore cannot validate RQ4, ICC or
reachability. This departs from the proposal's plan (400 human labels, 200 per model,
stratified over N and judge-human disagreement, two annotators, exact count plus
instance-level error types); the instance-level error types were not annotated.

**Blind labeling tooling.** `countprobe/label_tool.py` is now a blind offline sheet and an
alternative main-arm sampler. `--sample` reads an existing mapping (read-only; never
overwrites tracked sample files) and renders cards showing only an opaque `image_id`, the
category and an opaque alias (`blind_images/img_XXXX.png`); N, model, prompt_id, seed,
phrasing, scene, layout and original filename are absent from the HTML and its attributes.
`--from-run` builds a new main-arm sample from a run directory, splits the total evenly
across models and requested counts, prefers a half-and-half mix of YOLO-correct and
YOLO-wrong images inside each model x N cell, writes an explicit `--sample-out` mapping
(required; refuses to overwrite unless `--force`), and emits the sheet. That proposed
sampler is **not** how the committed sample was drawn: the committed labels come from
`scripts/make_label_sample.py` + `make_label_sheets.py` (deterministic lowest seeds, not
correctness-enriched), whereas `label_tool --from-run` would be correctness-balanced. Use
`label_tool --sample` to render the committed mapping. `scripts/assemble_labels.py` joins
raw `image_id,human_count` files to paired sample mappings (repeatable `--raw`/`--sample`),
checks duplicate or unknown ids, and writes the labels contract; the committed two-model
labels are rebuilt from `raw_A.csv` + `sample_sd15.csv` and `raw_B.csv` + `sample_sdxl.csv`
with `--annotator A` (the earlier AI labels); the human labels are rebuilt from
`raw_H.csv` + `sample.csv` with `--annotator H`.

**Code.**

- `countprobe/judges.py`, `count_at_thresholds()`: one detection pass at the lowest
  confidence threshold, with counts at every requested threshold derived from the same
  boxes (`--confs` defaults to 0.15, 0.25, 0.5), written per image to `yolo_counts.jsonl`.
  These are the measurements the audit checks; the module docstring states that the audit
  reverses the roles, with the human labels as the reference.
- `countprobe/audit.py`, the module that carries the arm. Run with
  `python -m countprobe.audit --labels results/labels/labels_human.csv`
  `--judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit`.
  Inside: `load_labels()` / `aggregate_labels()` read the reference labels (one row per image
  and annotator, averaged and rounded half up if multiple annotators); `annotator_agreement()`
  reports that agreement is not estimable with a single annotator; `join_verified()` joins
  labels to detector counts and counts dropped rows rather than discarding them silently;
  `stratum_row()` with `bootstrap_ci()` computes per-N exact agreement, judge and
  reference exact rates, the paired judge-minus-reference difference, signed bias, MAE,
  Cohen's kappa and quadratic weighted kappa with prompt-cluster bootstrap intervals
  (resampling `(model, prompt_id)` clusters within each model x N stratum, keeping all
  images of a selected prompt). `sensitivity()` fits the N-trend of the exact rate
  separately for detector and reference on the same labeled images and returns a written
  verdict; `response_curve` reports the detector and reference per-N means, their OLS
  slopes, and a paired cluster-bootstrap interval for label-minus-detector; `bias_correction()`
  applies the measured per-count bias to unlabeled images as a crude first-order check.
- `countprobe/analyze_reliability.py`: the analysis re-run where needed. It fits the
  response slope as OLS on prompt means with prompt-cluster bootstrap CIs, computes ICC(1)
  per N and pooled with prompt-cluster CIs, reachability and success@k with Wilson and
  cluster-bootstrap intervals, matched-k = 8 reachability, held-out success@k scored on
  the untouched last 8 seeds (SD1.5 only), and exact one-sided 95% Clopper-Pearson
  zero-success bounds (17.1% for 0/16, 31.2% for 0/8; not the rule of three). With
  `--labels` it also writes the human-label overlay (`human_overlay.png`).
- `countprobe/label_tool.py` and `scripts/assemble_labels.py`: described above; the sheet's
  "Download CSV" button emits `image_id,annotator,human_count`, and image aliases are
  copies, not links to the original filenames.
- `scripts/threshold_sensitivity.py`: re-runs the reliability, audit (accuracy and
  response-curve) and intervention analyses at 0.15/0.25/0.5 from the stored counts and
  writes `results/study/threshold_sensitivity.json`.
- `countprobe/contact_sheet.py`: labeled contact sheets (`sheet_all.png`, `sheet_n{N}.png`)
  captioned with N, seed and category for viewing; it is a viewing aid, not the labeler of
  record (the blind sheets hide N).

**Analysis run.** The pipeline is complete and the numbers are in `results/study/audit/`.
The final order is:

```bash
# build the committed sample + blind sheets (or use make_label_sample/make_label_sheets)
bash scripts/prepare_labels.sh                 # SD1.5: waits for 1,120 images
MODEL=sdxl bash scripts/prepare_labels.sh      # SDXL: waits for 560 images
python -m countprobe.label_tool --sample results/labels/sample.csv \
    --out results/labels/sheet.html            # blind sheet for the committed mapping

# rebuild labels.csv from the raw annotator CSVs and paired sample mappings
python -m scripts.assemble_labels \
    --raw results/labels/raw_A.csv --sample results/labels/sample_sd15.csv \
    --raw results/labels/raw_B.csv --sample results/labels/sample_sdxl.csv \
    --annotator A --out results/labels/labels.csv

# audit, threshold sensitivity and reliability overlay
python -m countprobe.audit --labels results/labels/labels.csv \
    --judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit
python scripts/threshold_sensitivity.py
python -m countprobe.analyze_reliability --run results/study --conf 0.25 \
    --labels results/labels/labels.csv
```

**Deliverable.**

- `results/study/audit/audit_by_n.csv`: one row per requested count, pooling the two models
  (56-58 labelled images per count), with exact agreement and its interval, judge and
  reference exact rates, paired judge-minus-reference difference, signed bias with
  interval, MAE, kappa, weighted kappa, and the raw and bias-corrected rates for the
  unlabeled images at that count.
- `results/study/audit/response_curve_by_n.csv`: per model x N detector and reference
  means, exact rates, their OLS slopes and the paired label-minus-detector slope
  difference with interval.
- `judge_vs_human_by_n.png` (YOLO vs the human labels), `judge_bias_by_n.png` and `agreement_by_n.png`.
- `results/study/audit/audit.json`: overall, per-N and per-category numbers plus a
  `sensitivity` block (judge and reference slopes with intervals, paired slope
  difference, Spearman correlations, direction, verdict) and a `response_curve` block
  (per-model detector/reference means, slopes, paired slope differences, N = 10 means).
- `results/study/audit/audit_by_category.csv`: the same headline numbers per category,
  secondary, because a detector may fail on a category rather than on a count.
- `results/study/reliability/human_overlay.png`: mean counted objects under YOLO and the
  human labels.
- `results/study/audit/human_vs_ai.json` (`scripts/compare_annotators.py`): agreement
  between the human labels and the earlier AI labels.

**What the audit found.** Detector counts equal the human count on 0.56 of images
(95% CI [0.51, 0.61]); mean signed bias is -0.86 objects (CI [-1.34, -0.46]) and MAE is
1.40. Bias grows from -0.11 objects at N = 2 to -2.74 at N = 10 (MAE 0.29 -> 3.33), and
exact agreement falls from 0.80 to 0.34. Detector-human kappa is 0.61 [0.52, 0.69]
and quadratic-weighted kappa 0.74 [0.62, 0.87]; these are agreement between the detector
and the human labels, not inter-human agreement. The paired judge-minus-reference
exact-rate difference is +0.030 [-0.010, 0.072] overall; per count its interval includes 0
except at N = 5 (+0.155 [0.035, 0.288]). The exact-accuracy N-trend survives the change of
instrument: the judge slope is -0.0605 [-0.0765, -0.0426], the human slope -0.0615
[-0.0756, -0.0461], and their difference is +0.0009 [-0.0129, 0.0163] (includes 0); the
verdict is "same direction (decreasing)". The response curve is detector-dependent: on
the labelled subset the human means rise at 1.24 [0.89, 1.73] objects per requested object
on SD1.5 and 1.52 [1.16, 2.00] on SDXL, against detector subset slopes of 0.93
[0.67, 1.20] and 1.24 [1.00, 1.51]; paired label-minus-detector slope differences are
+0.31 [0.03, 0.68] and +0.28 [0.06, 0.58]. At N = 10 on the labelled subset the human
means are 11.66 (SD1.5) and 14.69 (SDXL) against detector means of 8.76 and 12.10. The full main-arm detector slopes are 0.89
[0.70, 1.10] and 1.28 [1.06, 1.53].
The SD1.5 human slope interval includes 1, so we do not claim a universal
"within 1.3 objects" result. Threshold sensitivity confirms the accuracy-trend conclusion
at 0.15/0.25/0.5 (judge-minus-reference slope differences +0.0044 [-0.0083, 0.0179],
+0.0009 [-0.0129, 0.0163], +0.0007 [-0.0135, 0.0155], all including 0), and the
response-curve distortion at 0.25/0.5 (+0.315 [0.027, 0.684] / +0.278 [0.061, 0.584] and
+0.491 [0.144, 0.989] / +0.503 [0.157, 0.962]) but not at 0.15 (+0.165 [-0.068, 0.434]
SD1.5, +0.155 [-0.006, 0.374] SDXL). With the earlier AI labels instead, every conclusion
is the same (agreement 0.50, N = 10 reference means 11.69/14.62). The primary threshold 0.25 was chosen for the
reported analyses but was not pre-registered.

**Report section.** "Detector audit and sensitivity" (it expands section 2.3 of
`docs/process/proposal.md` and reports item 5 of the expected results list).

### (c) What this does not settle

- The 400 labels are 200 per model and 28-29 per requested count per model (56-58 pooled
  per N): 14.3% of the 2,800-image bank and 23.8% of the 1,680-image main arm. They can
  estimate a per-count rate and bias; they cannot certify every prompt or counts
  unrepresented in the labeled set.
- The labels come from **one human annotator**. There is no second human annotator, no
  inter-human kappa and no adjudication, so the proposal's two-annotator criterion is only
  partly met. The reported kappa (0.61) is detector-human agreement, not agreement
  between people, and the earlier AI labels are a comparison, not a second rater. The
  audit cannot show that a second person would agree with these counts.
- Because the labels are main-arm only (numeral, plain, no layout), they cannot validate
  RQ4 (phrasing, scene, layout), ICC or reachability. The label-based N-trend and
  agreement statistics are therefore about the main arm. Reachability and ICC remain
  detector-based quantities; matched-k = 8 reachability, the exact 0/16 and 0/8 bounds and
  the SD1.5-only held-out check are documented in the report and in section TA-2(c).
- The committed sample is not correctness-enriched and not proportional: within each N it
  takes the deterministic lowest 2-3 seeds per prompt and makes no random draw from the
  whole bank. The exact rates on the labeled subset are therefore not bank-wide rates;
  the audit reports the labeled rates and the unlabeled rates side by side
  (`unlabeled_judge_exact` and `unlabeled_corrected_exact` per count) instead of
  substituting one for the other. A different `label_tool --from-run` sample would be
  correctness-balanced and not comparable to these labels.
- `audit_by_n.csv` pools the two models at each count (56-58 images). Per-model response
  curves, slopes and paired label-minus-detector differences are reported separately in
  `response_curve_by_n.csv` and `audit.json`; the pooled rows are not a per-model
  agreement claim.
- Because the labels are main-arm only, the N = 4 and N = 8 strata are not contaminated by
  the phrasing or scene arms. The tradeoff is that the labels say nothing about those
  intervention arms.
- Bias correction is first-order: it subtracts the measured mean bias at each N and
  assumes that bias is additive and constant there. The audit states this and reports the
  corrected rate next to the raw one, never instead of it.
- Merge errors, blur and occlusion at high counts are hard for a human annotator too. If two
  instances touch, the reference count itself is contestable, so the audit measures
  agreement between two fallible annotations, not truth. That is why the paired
  differences and slope comparisons carry the argument rather than a bare accuracy, and
  why per-count kappa (undefined in degenerate strata and unstable at high N, e.g. 0.28
  at N = 8) and weighted kappa are reported with that caveat.
- It does not make the high-count results detector-free. The exact-accuracy trend survives
  under the human labels, but the response curve at high N is detector-dependent
  (human slopes 1.24/1.52 against full main-arm detector slopes 0.89/1.28), and the
  distortion is robust at 0.25/0.5 but not at 0.15. With one annotator, this is a narrower
  claim than the proposal's two-annotator "human labels win" criterion.

---

## TA-2: coverage of prompt templates and scenes

### (a) What the TA is worried about in our setup

The proposal's intervention set was three phrasings (numeral, word, "exactly N") on one
scene (a plain table), with a grid-layout condition. That is a clean factorial contrast,
but it is a narrow slice of how a person actually asks for a number in a chat box, and it
says nothing about the scenes images are actually wanted in. A recommendation derived only
from "digit versus word on a white table" would not transfer to real use, which is exactly
the "recommendations" half of the TA's point. The TA also asks for the effect to be
measured comprehensively, which implies more than one scene level and more than one
template per idea.

### (b) The concrete change

**Arms.** The suite went from 3 phrasings to 5, and from 1 scene to 3 scene-complexity
levels, as two new arms in `countprobe/design.py:DESIGNS`; the layout arm uses a
"arranged in a single row" hint:

| Arm | Grid | Prompts | Seeds | Images (SD1.5) | Question it answers |
|---|---|---|---|---|---|
| `main` | 10 categories × 7 counts × numeral × plain | 70 | 16 | 1,120 | headline reliability analysis |
| `phrasing` | 10 categories × {4, 8} × 4 extra templates × plain | 80 | 8 | 640 | does the surface form of the request move the count |
| `scene` | 10 categories × {4, 8} × numeral × {cluttered, realistic} | 40 | 8 | 320 | does scene complexity cost count fidelity |
| `layout` | 10 categories × {4, 8} × numeral × plain, single row | 20 | 8 | 160 | can a spatial hint change the count |

The reference cell (numeral, plain, N in {4, 8}) is already in `main` at k = 16, so the
intervention arms only add the cells they are about; prompts appearing in two arms are
generated once, with the larger seed budget. That gives **2,240 unique images for SD1.5
across all four arms**, plus **560 images for SDXL on the main arm only (k = 8)**, for
**2,800 images in total**. The SDXL intervention arms were not generated, so the total
stays 2,800 rather than the full both-models four-arm grid (D1/D8 in
`docs/process/deviations.md`).

**Code.**

- `countprobe/prompts.py:PHRASINGS` = numeral, word, explicit, collection, casual, and
  `prompt_text()` as the single source of truth. For N = 8, apple, plain:
  - numeral: `A photo of 8 apples on a plain white table.`
  - word: `A photo of eight apples on a plain white table.`
  - explicit: `A photo of exactly 8 apples on a plain white table. There are exactly 8 apples in the image, no more, no fewer.`
  - collection: `A photo of a set of 8 apples on a plain white table.` (the "a set of" or
    asset-sheet form)
  - casual: `Can you show me a picture with 8 apples on a plain white table?` (the
    conversational form, the way a person asks in a chat box)
- `countprobe/prompts.py:SCENES` = plain, cluttered, realistic, resolved by `location()`.
  - plain: `on a plain white table`
  - cluttered: `on a wooden table with a few other objects around`
  - realistic: per category, through `REAL_LOCATIONS`, for example apple
    `on a kitchen counter next to a cutting board and a bowl`, car
    `parked on a street with buildings and other cars in the background`.
- `countprobe/prompts.py:build_prompts()` builds the cartesian grid, `prompt_id()` gives a
  stable id that encodes phrasing, scene and layout, and `seeds_for()` derives
  deterministic seeds, so the new cells are reproducible and comparable to `main`.
- `countprobe/design.py:study_prompts()` deduplicates across arms and keeps the larger
  seed budget, and `describe()` prints the per-arm prompt and image counts.
- `countprobe/analyze_interventions.py`: paired contrasts (pooled and per N in {4, 8})
  on exact rate, mean count and images per success, against the numeral/plain/no-layout
  reference cell, paired on category × N with a 95% prompt-cluster bootstrap. The joint
  effectiveness rule and the 2x decision rule were set before the intervention results were
  analysed but are not in the proposal; untested cells are marked `tested=false` / `not tested`. A run with `--conf 0.15` or
  `0.5` (or `scripts/threshold_sensitivity.py`) re-estimates the same contrasts.

**Analysis run.** The pipeline is complete; the intervention arms have been generated and
analysed. The final
commands are `python -m countprobe.analyze_interventions --run results/study --conf 0.25`
for the primary table, and `python scripts/threshold_sensitivity.py` for the 0.15/0.25/0.5
sensitivity. The outputs are in `results/study/interventions/` (`interventions.json`,
`interventions_by_arm.csv`, `decision_rule.md`, and the figures) and
`results/study/threshold_sensitivity.json`. Reliability is produced by
`python -m countprobe.analyze_reliability --run results/study --conf 0.25 --labels
results/labels/labels.csv`; its `reliability_summary.csv` and `reliability.json` carry
mean count, exact rate, reachability, success@k, images per success, the OLS slope,
ICC and stable-wrong-mode share.

**What the intervention arms found.** All contrasts are exploratory (no multiplicity
correction), cover **SD1.5 at N = 4 and N = 8 only**, and use YOLO counts. At the primary
threshold 0.25, **no pooled level and no per-N cell meets the joint effectiveness
rule** (both the exact-rate and mean-count 95% intervals exclude 0). Individual contrasts
still show what the prompts move: "exactly N" raises the mean count (pooled +1.40
[0.49, 2.42]; +1.8 objects at N = 8 [0.02, 3.67]) while exact rate is unchanged; a
cluttered scene lowers the mean count (pooled -1.37 [-2.47, -0.43]; -2.6 at N = 8
[-4.52, -1.14]); casual phrasing lowers the N = 4 exact rate by about 10 percentage points
[-17, -2.5]; and the row hint lowers the N = 8 exact rate by about 8 points [-15, -2.5].
Casual phrasing meets the joint heuristic at 0.15 (pooled and at N = 8) but not at 0.25 or
0.5, so it is not robust. Under the 2x decision rule, no prompt-side remedy is
recommended over retrying; alternatives can be slightly cheaper per success — N = 4 retry
0.300 exact / 3.3 images vs cluttered 0.3125 / 3.2; N = 8 retry 0.09375 / 10.7 vs word or
realistic 0.125 / 8.0 — but are below 2x, so the heuristic keeps retry. "Keep retry" does
not mean retry is free. Cells without prompt-side remedies (SD1.5 at N = 2, 3, 5, 6, 10;
every SDXL cell) were not tested and are marked as such in `decision_rule.md`.

**Deliverable.**

- `results/study/interventions/interventions.json`: paired contrasts for phrasing, scene
  and layout (pooled and per N = 4, 8) on exact rate, mean count and images per success,
  with intervals, plus the effectiveness verdicts and the 2x decision rows with
  tested/untested flags.
- `results/study/interventions/interventions_by_arm.csv`: per model × arm level × N
  summaries (mean count, exact/over/under rates, between/within-prompt spread, images per
  success, success@4/success@8).
- `results/study/interventions/decision_rule.md`: the generated remedy table and the
  explicit policy rule, marking untested cells and showing retry and best
  alternative costs separately.
- Figures: `interventions_exact_rate.png`, `interventions_mean_count.png`,
  `scene_effect.png` and `cost_of_remedies.png`.
- `results/study/threshold_sensitivity.json`: the same contrasts re-estimated at 0.15,
  0.25 and 0.5.

**Report section.** "Prompt and scene coverage" (it extends section 2.2 of
`docs/process/proposal.md` and feeds RQ4 and the decision rule).

### (c) What this does not settle

- Five templates and three scene levels are still a template set, not the space of real
  prompts. There are no multi-object prompts, no long natural-language descriptions, no
  negative prompts, and no user-written queries; the templates were authored by us, so
  they carry our idea of what "casual" means.
- Each category has exactly one realistic location sentence, so the scene effect is
  entangled with that one sentence. A rigor test would need two locations per category.
- The new cells run at k = 8 seeds, not 16. A prompt that fails all 8 seeds has an exact
  one-sided 95% Clopper-Pearson upper bound of **31.2%** on its per-seed success
  probability (17.1% for 0/16), not the rule of three (37% / 19%). So the phrasing and
  scene arms support comparisons of counts and costs, not strong unreachability claims.
  Reachability at matched k = 8 is 0.829 [0.724, 0.899] for both models (SD1.5's first 8
  seeds; SDXL's only 8), and SD1.5's average over all 8-seed subsets is 0.783 [0.712,
  0.848], so SDXL is not worse at equal budget. The held-out success check exists only
  for SD1.5, which has 16 seeds per prompt.
- RQ4 is measured on **SD1.5 at N = 4 and N = 8 only** and uses **YOLO counts only**. No
  prompt-side remedies were run for SDXL or for the other requested counts, so those
  cells are untested and no recommendation is made for them. The labels are main-arm
  only (one human annotator), so they cannot validate the intervention arms, ICC or
  reachability; with no second annotator the proposal's two-annotator/kappa >= 0.6/
  adjudication criterion is only partly met.
- The effectiveness verdict is not robust to the detector threshold: casual phrasing
  meets the joint heuristic at 0.15 but not at 0.25 or 0.5, and no level meets
  it at 0.25. The joint effectiveness rule and the 2x decision rule were set before
  the intervention results were analysed but are not in the proposal, and all contrasts are exploratory without multiplicity
  correction.
- The categories remain the ten COCO classes that the detector can count
  (`countprobe/prompts.py:CATEGORIES`), prompts are English only, and the models are the
  two open ones that fit an 8 GB laptop GPU. Real-world coverage is improved, not
  established.

---

## Mapping from comment to arm, deliverable and report section

| Comment | Experiment arm | Code | Deliverable (figure / table) | Report section (working title) |
|---|---|---|---|---|
| TA-1 | Human-label audit sample (main arm only): 400 images, 200 per model, 28-29 per N per model, deterministic lowest 2-3 seeds per prompt; one human annotator blind to N (earlier AI labels kept for comparison) | `scripts/make_label_sample.py`, `scripts/make_label_sheets.py`, `scripts/make_blind_sheets.py`, `scripts/compare_annotators.py`, `countprobe/label_tool.py` (blind sheet), `countprobe/audit.py` (agreement, response curve, sensitivity), `scripts/threshold_sensitivity.py`, against `countprobe/judges.py` and `countprobe/analyze_reliability.py` | Fig. detector vs human exact rate and signed bias vs N, plus agreement; Table per count of agreement, bias, MAE, kappa, weighted kappa; response-curve comparison; sensitivity verdict and threshold sensitivity appendix | Detector audit and sensitivity |
| TA-2 | `phrasing` (4 extra templates, N in {4, 8}), `scene` (2 extra levels, N in {4, 8}) and `layout` (single row, N in {4, 8}) arms, k = 8, SD1.5 only, against the numeral/plain/no-layout k = 16 reference | `countprobe/prompts.py` (`PHRASINGS`, `SCENES`, `REAL_LOCATIONS`, `prompt_text`), `countprobe/design.py`, `countprobe/analyze_interventions.py` | Fig. response curves by phrasing and scene; Table paired contrasts (pooled and N = 4, 8) on exact rate and mean count; Table images per success per remedy with the 2x decision rule | Prompt and scene coverage |

Both rows feed the same closing deliverable, the decision rule (retry, rephrase, change the
scene, or use a layout), because both comments are asking whether the recommendation is
robust rather than only whether the headline number is. The joint effectiveness rule and
the 2x decision rule were set before the intervention results were analysed but are not
in the proposal, and RQ4 is measured on
SD1.5 at N = 4/8 only.

---

## What was delivered

| Item | Status | Where it landed |
|---|---|---|
| Stratified 400-image main-arm sample and blind labeling sheet | done | `results/labels/sample.csv`, `sample_sd15.csv`, `sample_sdxl.csv`; `scripts/make_label_sample.py`, `scripts/make_label_sheets.py`; `countprobe/label_tool.py` (blind sheet; alternative correctness-balanced sampler) |
| 400 human labels, 200 per model, 28-29 per N per model (one annotator, blind to N, main arm, deterministic lowest seeds) | done | `results/labels/labels_human.csv` (raw `raw_H.csv`); agreement, bias, MAE and kappa per count in `results/study/audit/audit.json`; human vs earlier AI labels in `human_vs_ai.json`. No second human annotator, so no inter-human kappa; proposal criterion partly met |
| Detector audit and sensitivity re-analysis | done | `results/study/audit/audit.json` (sensitivity + response_curve blocks), `audit_by_n.csv`, `response_curve_by_n.csv`, figures; the exact-accuracy trend keeps its direction and its slope difference CI includes 0; the response curve is detector-dependent. Human labels from one annotator |
| Threshold sensitivity | done | `results/study/threshold_sensitivity.json` at 0.15/0.25/0.5; reliability and accuracy conclusions keep direction; response-curve distortion robust at 0.25/0.5 but not 0.15; primary 0.25 chosen for the reported analyses but not pre-registered |
| Held-out and matched-k reachability | done | `results/study/reliability/heldout_success.csv` (untouched last 8 seeds; SD1.5 only), `reachability_matched.csv`; matched k = 8 is 0.829 [0.724, 0.899] for both models; 0/16 bound 17.1%, 0/8 bound 31.2% (exact Clopper-Pearson) |
| `phrasing` arm (4 extra templates) | done | 640 SD1.5 images; exploratory paired contrasts in `results/study/interventions/interventions.json`; RQ4 is SD1.5 at N = 4/8 only |
| `scene` arm (2 extra levels) | done | 320 SD1.5 images; same files |
| `layout` arm | done | 160 SD1.5 images; same files |
| Paired-contrast step for RQ4 | done | `countprobe/analyze_interventions.py` (bootstrap over prompts, paired on category × N; pooled and per-N exact-rate/mean-count contrasts; no intercept/slope treatment model; exploratory, no cell meets the joint rule at 0.25) |
| Figures and report sections | done | `docs/figures/`, `docs/final_report.md`, `assets/Group22_Prompt_or_Dice_Roll.pptx` |

The honest caveats from section (c) above still hold: five templates and three scenes are
not the space of real prompts, each category has one realistic location sentence, the
intervention cells run at k = 8 and only on SD1.5 at N = 4/8 with YOLO counts, and the
400 labels come from one human annotator (no second annotator, no inter-human kappa,
proposal criterion partly met) and cover the main arm only, so they cannot validate RQ4,
ICC or reachability. All of it is measured on two open models that fit on one 8 GB laptop GPU.

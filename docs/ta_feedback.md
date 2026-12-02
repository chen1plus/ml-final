# TA feedback on the proposal, and what we changed

**Date:** 2026-12-03
**Provenance:** mid-course TA feedback on the proposal presentation (11/03); transcribed
from the grading sheet, column header "TA". The comments are reproduced verbatim below,
including the TA's own wording and punctuation.

**Status of results (updated 2026-12-03):** the study has been run and the numbers are in
`docs/final_report.md`. Both comments are answered there: TA-1 in section 3 (400 hand
labels, stratified by requested count, plus the sensitivity re-analysis) and TA-2 in
section 5 (five templates, three scenes, and a layout hint, paired against the reference
cell). The audit found that the detector's bias grows from -0.14 objects at N = 2 to -2.72
at N = 10 while the accuracy trend is identical under hand counting; the intervention arms
found that prompt wording and scene move the mean count but none of them raises the exact
rate. The sections below describe the design that produced those numbers.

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
proposal as written cannot tell them apart. The original plan did contain 400 hand labels
and did promise κ and "judge bias by N and clutter" (`docs/proposal.md`, section 2.3), but
that is not yet the part the comment asks for: agreement reported per count with intervals,
and the headline N-trend re-measured on human counts, so that a high-count conclusion can
be shown to survive the instrument. One κ plus a bias curve does not tell you whether the
slope we report is the slope the humans would report.

### (b) The concrete change

**Arm.** A calibration arm over the generated bank: 400 images, sampled so that every
requested count is represented (the seven counts 2, 3, 4, 5, 6, 8, 10 of
`countprobe/prompts.py:COUNTS`), instead of a random sample that would be dominated by
whatever counts are common. Within each count the sampler round-robins across model and
detector-correctness cells, so detector-wrong images are not squeezed out by the much
larger detector-correct pool, and the sample is deterministic for a given seed. The
allocation is written to `sample.csv` next to the labeling sheet. Each image gets a human
exact count; the proposal's instance-level error tags (omission, merge, occlusion,
duplicate or reflection, category substitution) are the planned annotation layer on the
same sheet. The proposal's target is 200 labeled images per model; the current sampler
splits the 400 evenly across requested counts and then alternates across model and
correctness cells, so the per-model split is approximate rather than fixed.

**Code.**

- `countprobe/judges.py`, `count_at_thresholds()`: one detection pass at the lowest
  confidence threshold, with counts at every requested threshold derived from the same
  boxes (`--confs` defaults to 0.15, 0.25, 0.5), written per image to `yolo_counts.jsonl`.
  These are the measurements the audit checks; the module docstring now states that the
  audit reverses the roles, with labels as the reference.
- `countprobe/audit.py`, the module that carries the arm. Run with
  `python -m countprobe.audit --labels results/labels/labels.csv`
  `--judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit`.
  Inside: it loads the label table
  (`load_labels()`, `aggregate_labels()`, one row per image and annotator, human count
  averaged across annotators and rounded half up), checks the annotators against each
  other (`annotator_agreement()`, so the calibration sample is validated before it is
  trusted), joins labels to detector counts with the dropped rows counted rather than
  silently discarded (`join_verified()`), and computes per-count statistics through
  `stratum_row()` with `bootstrap_ci()`: exact agreement between detector and human,
  detector and human exact rates, the paired judge-minus-human difference, signed bias,
  MAE, Cohen's κ, and quadratic weighted κ, all with percentile bootstrap intervals
  resampling images within a stratum. `sensitivity()` then fits the N-trend of the exact
  rate separately for detector and human on the same labeled images and returns a written
  verdict; `bias_correction()` applies the measured per-count bias to the unlabeled
  images.
- `countprobe/label_tool.py`: the human side of the arm, and the sampling design in code.
  `build_sample()` samples K images per requested count (K is `--total` split evenly
  across counts, about 57 per count at 400 total), round-robins across model and detector
  correctness cells inside each count, and uses `pred_at_conf()` to read the detector
  count at the chosen threshold. `render_html()` writes one self-contained offline HTML
  labeling sheet (`--per-page` cards per page, no server and no network), and its
  "Download CSV" button emits exactly the contract `audit.load_labels()` reads
  (`image, prompt_id, model, n, category, seed, phrasing, scene, layout, annotator,
  human_count`). Full run:

  ```bash
  python -m countprobe.label_tool --from-run --run results/study \
      --out results/labels/sheet.html --total 400 --conf 0.25 --seed 0
  ```
- `countprobe/analyze.py`, `summarize()`: the detector-side baseline the audit is compared
  against, since it already reports exact rate and signed bias by N
  (`accuracy_vs_n.png`, `count_distribution.png`).
- `countprobe/analyze_reliability.py`, `load()` and `icc_oneway()`: the analysis that is
  re-run when the count series is swapped for a bias-corrected series, so the slope, ICC
  and reachability are recomputed rather than argued about.
- `countprobe/contact_sheet.py`: labeled contact sheets (`sheet_all.png`,
  `sheet_n{N}.png`) captioned with N, seed and category, to make hand counting practical.
  It is a viewing aid, not the labeler of record.

**Analysis run.** Three steps, in order. (1) Build the stratified sample and the labeling
sheet with `python -m countprobe.label_tool --from-run ...`. (2) Once the sheet comes
back, run the audit on it: `python -m countprobe.audit --labels results/labels/labels.csv
--judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit`. (3) Re-run
`python -m countprobe.analyze_reliability` on the bias-corrected count series.
**Pending:** generation and labeling are not done, so the audit has not produced numbers.
The pipeline runs; only the inputs are missing.

**Deliverable.**

- `audit_by_n.csv`: one row per requested count, pooling the two models, with number of
  images, exact agreement and its interval, detector and human exact rates, paired
  judge-minus-human difference, signed bias with interval, MAE, κ, weighted κ, and the raw
  and bias-corrected rates for the unlabeled images at that count.
- `judge_vs_human_by_n.png`: detector and human exact-count rate against N with 95%
  intervals, which is the TA's hypothesis (detector error rising with count) made directly
  readable instead of being inferred from one aggregate number.
- `judge_bias_by_n.png`: signed bias (judge minus human) by N, with interval.
- `agreement_by_n.png`: exact agreement, κ and weighted κ by N.
- `audit.json`: the same numbers plus a `sensitivity` block that holds the two fitted
  slopes (detector and human, with intervals), the paired slope difference, the Spearman
  correlations, whether the headline claim is supported under each instrument, and a
  written verdict, one of "not robust, the N-trend flips with the counting instrument",
  "same direction but the slope differs", or "same direction, detector error does not
  explain the trend".
- `audit_by_category.csv`: the same headline numbers per category, secondary, because a
  detector may fail on a category rather than on a count.

**Report section.** "Detector calibration and sensitivity" (working title, provisional
numbering; it expands section 2.3 of `docs/proposal.md` and reports item 5 of the expected
results list).

### (c) What this does not settle

- 400 labels is under 10% of the 4,480-image bank, roughly 200 per model. It can estimate
  a per-count rate and bias, not certify every prompt, and it cannot certify counts that
  are unrepresented in the labeled set.
- The label-based re-measurement is aggregate. With roughly 200 labeled images per model,
  spread over 7 counts and 10 categories, the human counts support the N-trend and the
  agreement statistics, not a per-prompt reachability estimate; reachability at k = 16 stays a
  detector-based quantity and is reported with that caveat.
- The labeled subset is deliberately enriched: the sampler round-robins across detector
  correctness, so detector-wrong images are over-represented relative to the bank. That is
  the right design for κ and for finding failure modes, but it means the exact rates on
  the labeled subset are not bank-wide rates. The audit therefore reports the labeled
  rates and the unlabeled rates side by side (`unlabeled_judge_exact` and
  `unlabeled_corrected_exact` per count) instead of substituting one for the other.
- `audit_by_n.csv` pools the two models at each count. A per-model split is needed before
  any drift is attributed to one model rather than to the detector in general.
- At N = 4 and 8 the labeled pool can include images from the phrasing and scene arms,
  because the sampler draws from the whole generated bank. The human-measured N-trend at
  those counts therefore averages over conditions. The bias correction stays internally
  consistent, since it subtracts the same per-count bias from the same bank, but that bias
  is an average over conditions rather than a main-grid-only estimate.
- Bias correction is first-order: it subtracts the measured mean bias at each N and
  assumes that bias is additive and constant there. The audit states this and reports the
  corrected rate next to the raw one, never instead of it.
- Merge errors at high counts are hard for humans too. If two instances touch, the label
  itself is contestable, so the audit measures agreement between two fallible annotations,
  not truth. That is why κ (undefined in degenerate strata, and reported as such) and
  weighted κ are reported rather than a bare accuracy.
- It does not make the high-count results detector-free. If the audit shows drift at
  N ≥ 8, the honest outcome is a narrower claim about high counts plus a corrected
  headline number, not a repaired experiment.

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
levels, as two new arms in `countprobe/design.py:DESIGNS`:

| Arm | Grid | Prompts | Seeds | Question it answers |
|---|---|---|---|---|
| `main` | 10 categories × 7 counts × numeral × plain | 70 | 16 | headline reliability analysis |
| `phrasing` | 10 categories × {4, 8} × 4 extra templates × plain | 80 | 8 | does the surface form of the request move the count |
| `scene` | 10 categories × {4, 8} × numeral × {cluttered, realistic} | 40 | 8 | does scene complexity cost count fidelity |
| `layout` | 10 categories × {4, 8} × numeral × plain, single row | 20 | 8 | can a spatial hint change the count |

The reference cell (numeral, plain, N in {4, 8}) is already in `main` at k = 16, so the
intervention arms only add the cells they are about; prompts appearing in two arms are
generated once, with the larger seed budget. Per the module docstring this is 2,240 unique
images per model, 4,480 for SD1.5 plus SDXL.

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

**Analysis run.** `python -m countprobe.analyze_reliability --run results/<arm>_<model>
--conf 0.25`, once per arm and per model. It returns, per model and requested count,
`mean_count`, `exact_rate`, `reachable_rate`, the `success@k` curve and
`images_per_success` (`reliability_summary.csv`), plus the bootstrapped slope
(`slope_with_ci()`), the ICC (`icc_oneway()`) and the stable-wrong-mode share
(`reliability.json`), with `response_curve.png`, `reachability.png` and
`success_at_k.png`. The phrasing and scene effects are then read as paired contrasts
against the numeral/plain reference cell (same category, same N) on both intercept and
slope, and compared on `images_per_success`. The explicit contrast step is analysis code
still to be written; the arms, the per-arm statistics and the cost column it consumes are
in place. **Pending:** no arm has been generated yet, so no contrast has been estimated.

**Deliverable.**

- Figure: response curves by phrasing and by scene level against the numeral/plain
  reference, with the identity line (`response_curve.png` per arm, combined in the
  report).
- Table: paired contrasts at N in {4, 8}, with intervals, on intercept and slope.
- Table: `images_per_success` for each remedy (retry, rephrase, change the scene, use a
  layout), which is what turns the contrast into a recommendation, and the same quantity
  the deck's "retrying vs. new phrasing vs. grid" box promises.

**Report section.** "Prompt and scene coverage" (working title, provisional numbering;
extends section 2.2 of `docs/proposal.md` and feeds RQ4 and the decision rule).

### (c) What this does not settle

- Five templates and three scene levels are still a template set, not the space of real
  prompts. There are no multi-object prompts, no long natural-language descriptions, no
  negative prompts, and no user-written queries; the templates were authored by us, so
  they carry our idea of what "casual" means.
- Each category has exactly one realistic location sentence, so the scene effect is
  entangled with that one sentence. A rigor test would need two locations per category.
- The new cells run at k = 8 seeds, not 16. That coarsens the reachability claim there:
  a prompt that fails all 8 seeds has a 95% upper bound of about 37% by the rule of three,
  against about 19% at k = 16. So the phrasing and scene arms support comparisons of
  counts and costs, not strong unreachability claims.
- The categories remain the ten COCO classes that the detector can count
  (`countprobe/prompts.py:CATEGORIES`), prompts are English only, and the models are the
  two open ones that fit an 8 GB laptop GPU. Real-world coverage is improved, not
  established.

---

## Mapping from comment to arm, deliverable and report section

| Comment | Experiment arm | Code | Deliverable (figure / table) | Report section (working title) |
|---|---|---|---|---|
| TA-1 | calibration sample over the generated bank: 400 hand labels, quota split evenly across requested counts | `countprobe/label_tool.py` (sample and sheet), `countprobe/audit.py` (agreement and sensitivity), against `countprobe/judges.py` and `countprobe/analyze.py` | Fig. detector and human exact rate versus N, plus signed bias versus N; Table per count of agreement, bias, MAE, κ, weighted κ; sensitivity verdict on the N-trend | Detector calibration and sensitivity |
| TA-2 | `phrasing` arm (4 extra templates, N in {4, 8}) and `scene` arm (2 extra scene levels, N in {4, 8}), k = 8, against the numeral/plain k = 16 reference | `countprobe/prompts.py` (`PHRASINGS`, `SCENES`, `REAL_LOCATIONS`, `prompt_text`), `countprobe/design.py` (`phrasing`, `scene`) | Fig. response curves by phrasing and scene; Table paired contrasts on intercept and slope; Table images per success per remedy | Prompt and scene coverage |

Both rows feed the same closing deliverable, the decision rule (retry, rephrase, change the
scene, or use a layout), because both comments are asking whether the recommendation is
robust rather than only whether the headline number is.

---

## What was delivered

| Item | Status | Where it landed |
|---|---|---|
| Stratified 400-image sample and labeling sheet | done | `results/labels/sample.csv`, `scripts/make_label_sample.py`, `scripts/make_label_sheets.py`, `countprobe/label_tool.py` |
| 400 hand labels, 200 per model, 28-29 per requested count | done | `results/labels/labels.csv`; agreement, bias, MAE and kappa per count in `results/study/audit/audit.json` |
| Detector sensitivity re-analysis | done | `results/study/audit/audit.json` (sensitivity verdict) and section 3 of the report; the accuracy trend survives, the response slope does not |
| `phrasing` arm (4 extra templates) | done | 640 images; paired contrasts in `results/study/interventions/interventions.json` and section 5.1 |
| `scene` arm (2 extra levels) | done | 320 images; same files |
| `layout` arm | done | 160 images; same files |
| Paired-contrast step for RQ4 | done | `countprobe/analyze_interventions.py` (bootstrap over prompts, paired on category x N) |
| Figures and report sections | done | `docs/figures/`, `docs/final_report.md`, `assets/final_talk.pptx` |

The honest caveats from section (c) above still hold: five templates and three scenes are
not the space of real prompts, each category has one realistic location sentence, the
intervention cells run at k = 8, and all of it is measured on two open models that fit on
one 8 GB laptop GPU.

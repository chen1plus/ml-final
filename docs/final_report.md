# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

**Course:** I2ML 2026, Term Project (Investigation Track)
**Report date:** 2026-12-03
**Proposal:** `docs/proposal.md` (submitted 2026-11-03), talk deck `assets/proposal_talk_v2.pptx`
**Artifacts:** image bank manifests, detector counts, human labels and every figure in this
report are produced by the scripts listed in section 9; the deck is `assets/final_talk.pptx`.

---

## Abstract

Counting is one of the weakest skills of text-to-image models, and existing benchmarks
report only *how often* the count is wrong. This project asks a different question: when
the count is wrong, is the failure a property of the **prompt** or of the **seed**? For
ten COCO object categories, seven requested counts and sixteen fixed seeds per prompt we
measure the number-response curve, decompose the count variance into between-prompt and
within-prompt components, and compute per-prompt reachability and success@k. We then test
three prompt-side interventions (phrasing template, scene complexity, spatial layout) and
calibrate the automatic counter against hand counts stratified by requested count, which
was the mid-course TA's main concern.

{{ABSTRACT_RESULTS}}

---

## 1. What is already known, and what is missing

The descriptive facts are not in dispute. T2ICountBench (Guo et al., 2026) finds that no
model exceeds 43% exact-count accuracy over 1-15 objects; GenEval 2 (Kamath et al., 2025)
finds counting is the weakest skill even for the strongest models (~70% for Gemini 2.5
Flash Image, 28.7% for SDXL); NumBench (Wadhwa et al., 2026) scores 640,000 prompts once
each and shows the requested count dominates every other factor.

All of these designs sample **one image per prompt** and report an accuracy. That
measurement cannot separate two worlds that need opposite advice:

- the model *can* draw six apples and this seed drew five, so retrying helps, or
- the model never draws six apples for this prompt, so retrying is wasted compute and the
  prompt has to be restructured.

Separating them requires repeated sampling of the **same** prompt, which none of the
benchmarks above does. Three measurements follow directly, and each is a research
question of the proposal:

| RQ | Question | Quantity |
|---|---|---|
| RQ1 | Does the generated count track the requested number, and does it differ by model? | slope of E[k\u0302 \| N] |
| RQ2 | Is the error structural or lottery? | ICC = between-prompt variance / total |
| RQ3 | Which prompts never succeed, and what does resampling buy? | reachability, success@k, images per success |
| RQ4 | Do prompt-side changes move the count? | phrasing, scene, layout contrasts |

---

## 2. Method

### 2.1 Sampling design

Four arms, one image bank (`countprobe/design.py`). The reference cell is the numeral
template, a plain white table and no layout instruction.

| Arm | Prompts | Seeds | Images per model | Question |
|---|---|---|---|---|
| main | 10 categories x 7 counts (2,3,4,5,6,8,10) | 16 | 1,120 | RQ1-RQ3 |
| phrasing | 10 categories x {4,8} x 4 extra templates | 8 | 640 | RQ4 |
| scene | 10 categories x {4,8} x 2 extra scenes | 8 | 320 | RQ4 |
| layout | 10 categories x {4,8} + "single row" hint | 8 | 160 | RQ4 |

Categories are ten COCO classes (apple, banana, cup, bottle, book, chair, car, dog, cat,
umbrella) so that a COCO detector can be used as the automatic counter. Seeds are
deterministic per prompt (a CRC32 of the prompt id), so the bank is exactly reproducible.

The five templates are numeral, word, explicit ("exactly N ... no more, no fewer"),
collection ("a set of N") and casual ("Can you show me a picture with N ..."), the last
two added in response to TA-2 as realistic ways users ask. The three scenes are a plain
white table, a cluttered wooden table, and a category-specific realistic location (for
example apples "on a kitchen counter next to a cutting board and a bowl", cars "parked on
a street with buildings and other cars in the background"). The layout arm appends
"arranged in a single row".

### 2.2 Models and generation

| Model | Checkpoint | Resolution | Steps | Guidance | Precision | Coverage |
|---|---|---|---|---|---|---|
| SD1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 512 | 24 | 7.0 | fp16 | all four arms, k = 16 |
| SDXL | `stabilityai/stable-diffusion-xl-base-1.0` | 768 | 24 | 7.0 | fp16 | main arm, k = 8 |

2,240 images for SD1.5 and 560 for SDXL, generated on one RTX 4060 Laptop (8 GB). SDXL is
a cross-model check on the response curve rather than a replication of every arm: at
768 px with the text encoders on CPU it takes 8.25 s per image on this card, versus 3.6 s
for SD1.5, so the full four-arm grid would have cost five hours instead of one.

### 2.3 Measurement and calibration

The automatic counter is YOLO11x (COCO classes) applied to every image in one detection
pass; counts at confidence thresholds 0.15, 0.25 and 0.5 are read from the same boxes, and
0.25 is the pre-registered primary threshold. Counts are *measurements*, not ground
truth, so a sample of images is counted by hand and the counter is calibrated against it.

**Labeling protocol.** Images are sampled evenly over the seven requested counts and
labelled on contact sheets that hide N (the annotator sees the category and the image, not
the number that was asked for). The count recorded is the number of distinct visible
instances of the requested category; a cut fruit counts as one instance per visible piece,
and a partially occluded instance counts if it is identifiable. {{ANNOTATOR_SENTENCE}}

### 2.4 Statistics

- **Response curve:** OLS slope of the prompt-mean count on N, with a 95% cluster
  bootstrap over prompts (2,000 resamples), reported per model.
- **Variance decomposition:** one-way random effects ICC(1) of the count within prompt,
  computed per requested count, with ANOVA variance components (unbalanced-group form).
- **Reachability:** a prompt is "reachable" if at least one of its seeds is exact. Because
  0/16 is not proof of impossibility, such prompts are reported with the rule-of-three
  upper bound (19%). success@k is the probability that a random k-subset of the seeds
  contains a correct image, averaged over prompts.
- **Held-out check:** each prompt's success probability is estimated on the first eight
  seeds and success@k is evaluated on the remaining eight, so "resampling helps" is not
  measured on the same seeds that defined reachability.
- **Interventions:** paired contrasts against the reference cell, paired on category x N,
  with a 95% prompt-level bootstrap; a contrast counts as effective only when the
  exact-rate and mean-count CIs both exclude zero.
- **Cost:** images per success = 1 / exact rate, and the decision rule recommends a remedy
  only when its success probability is at least twice the reference's.

---

## 3. What the detector is worth (TA-1)

{{AUDIT_SECTION}}

---

## 4. Results: is it the prompt or the dice roll?

{{RELIABILITY_SECTION}}

---

## 5. Results: do prompt changes help? (TA-2)

{{INTERVENTIONS_SECTION}}

---

## 6. A decision rule with numbers

{{DECISION_SECTION}}

---

## 7. What we do not claim

{{LIMITS_SECTION}}

---

## 8. Relation to the Investigation Track

The track asks for a documented limitation, an analysis of when and why it fails, and a
practical guideline. This project isolates a known severe failure, then measures the thing
accuracy benchmarks are not designed to measure: whether a wrong count belongs to the
prompt or to the seed. The output is a decomposition, a reachability test, a calibrated
instrument and a cost-based rule for when to retry and when to restructure.

---

## 9. Reproducing this report

```bash
bash scripts/run_study.sh          # generate -> judge -> analyse (~4 h on one 8 GB card)
python -m countprobe.label_tool --from-run results/study --out results/labels/sheet.html --total 400
```

{{REPRO_SECTION}}

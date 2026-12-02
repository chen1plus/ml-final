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

### 4.1 The number is read, but the count is dispersed (RQ1)

SD1.5 on the main arm (70 prompts, 16 seeds each) gives a response slope of
**0.89 (95% CI 0.70–1.10)** counted objects per requested object. The confidence
interval includes 1: on average, asking for two more objects buys about two more
objects. The **H1 prediction of a strongly sublinear slope is rejected** for SD1.5 at
these counts. What is true is saturation at the top: the mean counted count is

| N | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| E[counted] | 2.18 | 3.11 | 3.82 | 5.23 | 6.28 | 8.49 | 8.71 |

so between N = 8 and N = 10 the model gains 0.2 objects for two more requested, while
the spread across seeds (SD 5.2) dwarfs that gain. Exact accuracy falls from 0.61 at
N = 2 to 0.09 at N ≥ 8 (table below).

The dispersion is the finding: at N = 10 the *mean* is within 1.3 objects of the target
while only 9% of individual images hit it. This is why an accuracy number alone says
little about whether the model "knows" the number: it does, on average, and it is the
per-image variance that destroys accuracy.

| N | prompts | seeds | E[counted] | SD | exact rate | reachable | never reachable |
|---|---|---|---|---|---|---|---|
| 2 | 10 | 16 | 2.18 | 1.01 | 0.61 | 1.00 | 0.00 |
| 3 | 10 | 16 | 3.11 | 1.28 | 0.38 | 1.00 | 0.00 |
| 4 | 10 | 16 | 3.82 | 1.84 | 0.30 | 0.90 | 0.10 |
| 5 | 10 | 16 | 5.23 | 2.63 | 0.24 | 1.00 | 0.00 |
| 6 | 10 | 16 | 6.28 | 3.59 | 0.16 | 0.90 | 0.10 |
| 8 | 10 | 16 | 8.49 | 5.23 | 0.09 | 0.80 | 0.20 |
| 10 | 10 | 16 | 8.71 | 5.20 | 0.09 | 0.80 | 0.20 |

![Response curve](figures/response_curve.png)

### 4.2 Most of the error is the die at small counts, the scene at large ones (RQ2)

The pooled ICC for SD1.5 is 0.49, but that number is inflated by pooling counts whose
means differ by construction (the N trend itself counts as between-prompt variance).
The honest decomposition is the within-count one:

| N | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| ICC (within N) | 0.25 | 0.11 | 0.03 | 0.14 | 0.33 | 0.32 | 0.24 |

At N = 3–5 almost all count variance is seed-level: the seed decides, and the prompt is
not the problem. At N = 6–8 about a third is between-prompt: some prompts are
systematically harder. Only 4.3% of prompts have a single wrong count holding at least
half their seeds, so the two failure modes are not "one stable wrong answer" versus
"noise"; they are two ends of a continuum that shifts with N.

![ICC by N](figures/icc_by_n.png)

### 4.3 Resampling works, up to a price (RQ3)

91.4% of SD1.5 prompts succeed at least once in 16 seeds. Reachability falls with N:
20% of prompts are never exact in 16 seeds at N = 8 and at N = 10. Those prompts are not
proven impossible, the rule-of-three upper bound on their success probability is 19%,
but at k = 16 they are a different failure class from a prompt that succeeds one time in
six.

Resampling therefore has a price that grows with N. In-sample, success@8 is 0.995 at
N = 2 and 0.533 at N = 10. The right-hand panel below is the honest version: each
prompt's success probability is estimated on the first eight seeds and success@k is
scored on the remaining eight, which gives 0.977 at N = 2 and 0.639 at N = 10, and 0.908
versus 0.434 at k = 4.

![Reachability](figures/reachability.png)

![success@k](figures/success_at_k.png)

The cost of a correct image by retrying the same prompt is 1.6 images at N = 2, 4.1 at
N = 5 and 11.4 at N = 10. At N ≥ 8 a third of the retries are spent on prompts that will
not succeed at all, which is what the decision rule in section 6 uses.

{{SDXL_SENTENCE}}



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

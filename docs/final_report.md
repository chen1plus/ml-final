# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

**Course:** I2ML 2026, Term Project (Investigation Track)
**Team:** Team 22 — 王品媛、黃羿慈、陳弈嘉、謝承軒
**Report date:** 2026-12-15
**Proposal:** `docs/proposal.md` (submitted 2026-11-03), talk deck `assets/proposal_talk_v2.pptx`
**Artifacts:** image bank manifests, detector counts, human audit labels (plus the earlier
AI-generated labels, kept for comparison) and every figure in this report are produced by
the scripts listed in section 10; the deck is `assets/final_talk.pptx`. The prose and numbers here were checked manually against the
versioned JSON/CSV artifacts; `scripts/fill_report.py` copies figures and verifies that
every figure link resolves, and does not rewrite the report.

---

## Abstract

Counting is one of the weakest skills of text-to-image models, and existing benchmarks
report mainly *how often* a prompt fails. This project asks a different question: when the
count is wrong, is the failure a property of the **prompt** or of the **seed**? For ten COCO
object categories, seven requested counts and a fixed set of seeds per prompt (sixteen on
SD1.5, eight on SDXL) we measure number-response curves, decompose count variance into
between-prompt and within-prompt components, and compute reachability and success@k. We
test three prompt-side interventions (phrasing, scene complexity, layout) on SD1.5 at
N = 4 and N = 8, and we audit the automatic counter against 400 human labels counted
blind to N by one team member. An earlier AI-generated label set on the same 400 images
is kept only for comparison (human vs AI exact agreement 0.57, quadratic-weighted κ 0.92).
There is one human annotator, so there is no inter-human kappa and no adjudication; the
proposal's two-annotator / κ ≥ 0.6 / adjudication criterion is only **partly met**.

**Headline numbers.** On the full main-arm bank, YOLO counts give response slopes of
0.89 (95% CI 0.70–1.10) on SD1.5 and 1.28 (1.06–1.53) on SDXL. On the audited main-arm
subset (200 images per model) the human reference labels rise faster than the detector:
SD1.5 reference slope 1.24 (0.89–1.73) against the detector's 0.93 (0.67–1.20), a
label-minus-detector difference of +0.31 (0.03–0.68); SDXL reference 1.52 (1.16–2.00)
against 1.24 (1.00–1.51), difference +0.28 (0.06–0.58). The SD1.5 reference slope CI
includes 1, so we do not claim significant overshoot there; the detector understates the
slope, and "the mean is within 1.3 objects of the request" at N = 10 is a YOLO/SD1.5
statement only. Exact-count accuracy falls with N: 0.61 to 0.09 on SD1.5 and 0.74 to
0.12 on SDXL (YOLO, main arm). Pooled between-prompt ICC is 0.49 (0.40–0.57) on SD1.5
and 0.42 (0.28–0.57) on SDXL, but pooling is inflated by the N trend; within-count ICC
point estimates are mostly small, and none of the SDXL per-N estimates is distinguishable
from 0. In the sampled seeds, 91.4% (82.5–96.0) of SD1.5 prompts are reachable at
k = 16 and 82.9% (72.4–89.9) of SDXL prompts at k = 8; at a matched k = 8 budget both
are 82.9% (72.4–89.9). Held-out success@8 on SD1.5 (SDXL has no 8/8 split) is 1.00 at
N = 2, 0.40 at N = 8 and 0.50 at N = 10. The 400 human labels agree exactly with the
detector on 0.56 of images (0.51–0.61), the detector bias is −0.86 objects (−1.34 to
−0.46), and the judge-minus-reference exact-rate slope difference is +0.001
(−0.013 to 0.016), so the accuracy trend survives the audit while the response-curve
slope is instrument-sensitive.

**Interventions and rule.** Prompt-side remedies were tested only on SD1.5 at N = 4 and
N = 8. All 21 contrasts are exploratory, no multiplicity correction is applied, and at
the primary confidence threshold none meets our post-hoc joint effectiveness heuristic
(both exact-rate and mean-count CIs excluding 0). Explicit "exactly N" phrasing raises the
count and a cluttered scene lowers it, but neither moves exact rate detectably; casual
phrasing meets the joint heuristic only at confidence 0.15, not at 0.25 or 0.5, so it is
not robust. The 2× remedy rule and the joint effectiveness rule are post-hoc heuristics,
not requirements of the original proposal. A 0/16 prompt has an exact one-sided 95%
Clopper-Pearson upper confidence bound of 17.1% on its per-prompt per-seed success
probability (31.2% for 0/8); that is not a hard bound and not proof of impossibility.

---

## 1. What is already known, and what is missing

The descriptive facts are not in dispute. GenEval 2 (Kamath et al., 2025) finds counting
is the weakest skill even for the strongest models (~70% for Gemini 2.5 Flash Image,
28.7% for SDXL). T2ICountBench (Guo et al., 2026) evaluates counting over 1–15 objects by
drawing **four images per prompt** and scoring a prompt as successful if **at least one of
the four** has the exact count; its best model reaches 43% under this lenient
any-one-of-four protocol. That 43% is a prompt-level success rate under a four-sample
budget, not per-image exact-count accuracy. NumBench (Wadhwa et al., 2026) scores 640,000
prompts once each and shows that the requested count dominates every other factor.

These benchmarks report prompt-level accuracies or success rates under small fixed
sampling budgets. Even when a benchmark draws several images per prompt, as
T2ICountBench does, it collapses them into a single prompt-level score; the other designs
above either sample once or aggregate over the seeds they drew. None reports the
**prompt × seed distribution**: how many of a fixed prompt's seeds succeed, what share of
count variance is between prompts rather than between seeds of the same prompt, or which
prompts never succeed within a budget. A prompt-level score cannot separate two worlds
that need opposite advice:

- the model *can* draw six apples and this seed drew five, so retrying helps, or
- the model never draws six apples for this prompt within a practical number of tries, so
  resampling spends compute on a prompt that needs restructuring.

Separating them requires repeated sampling of the **same** prompt and a look at the
distribution, not only a success indicator. Three measurements follow directly, and each
is a research question of the proposal:

| RQ | Question | Quantity |
|---|---|---|
| RQ1 | Does the generated count track the requested number, and does it differ by model? | slope of mean counted objects on N, from the full bank and from the audited subset under both instruments |
| RQ2 | Is the error structural or lottery? | ICC = between-prompt variance / total, within each N, with prompt-cluster CIs |
| RQ3 | Which prompts never succeed, and what does resampling buy? | reachability at the sampled budget and at matched k = 8, held-out success@k, marginal images per success |
| RQ4 | Do prompt-side changes move the count? | paired phrasing, scene and layout contrasts (SD1.5, N = 4 and N = 8 only) |

---

## 2. Method

### 2.1 Sampling design

Four arms, one image bank (`countprobe/design.py`). The reference cell is the numeral
template, a plain white table and no layout instruction.

| Arm | Prompts | Seeds | SD1.5 images | SDXL images | Question |
|---|---|---|---|---|---|
| main | 10 categories × 7 counts (2, 3, 4, 5, 6, 8, 10), numeral, plain, no layout (70 prompts) | 16 (SD1.5), 8 (SDXL) | 1,120 | 560 | RQ1–RQ3 |
| phrasing | 10 categories × {4, 8} × 4 extra templates (80 prompts) | 8 | 640 | – | RQ4 |
| scene | 10 categories × {4, 8} × 2 extra scenes (40 prompts) | 8 | 320 | – | RQ4 |
| layout | 10 categories × {4, 8} plus a "single row" hint (20 prompts) | 8 | 160 | – | RQ4 |

SD1.5 covers all four arms (2,240 images); SDXL covers the main arm only (560 images);
the bank is 2,800 images in total. Categories are ten COCO classes (apple, banana, cup,
bottle, book, chair, car, dog, cat, umbrella) so that a COCO detector can be used as the
automatic counter. Seeds are deterministic per prompt (a CRC32 of the prompt id), so the
bank is exactly reproducible.

The five templates are numeral, word, explicit ("exactly N … no more, no fewer"),
collection ("a set of N") and casual ("Can you show me a picture with N …"). The three
scenes are a plain white table, a cluttered wooden table with other objects around, and a
category-specific realistic location (for example apples "on a kitchen counter next to a
cutting board and a bowl"). The layout arm appends "arranged in a single row". The proposal
and the proposal talk named a grid layout; the run used a single row instead, so whether
a grid helps is not tested here (deviations D8). The
realistic scene for cars reads "parked on a street with buildings and other cars in the
background": the prompt itself mentions other cars, which is a confound for the car
realistic cell and is treated as such in section 5.

### 2.2 Models and generation

| Model | Checkpoint | Resolution | Steps | Guidance | Precision | Coverage |
|---|---|---|---|---|---|---|
| SD1.5 | `stable-diffusion-v1-5/stable-diffusion-v1-5` | 512 | 24 | 7.0 | fp16 | all four arms, k = 16 on the main arm |
| SDXL | `stabilityai/stable-diffusion-xl-base-1.0` | 768 | 24 | 7.0 | fp16 | main arm only, k = 8 |

2,240 images for SD1.5 and 560 for SDXL (2,800 total), generated on one RTX 4060 Laptop
(8 GB). SDXL is a cross-model check on the response curve and variance split rather than
a replication of every arm. The realised generation time in the manifests averages
3.64 s per SD1.5 image at 512 px (136 minutes for the bank) and 11.63 s per SDXL image at
768 px (109 minutes); replicating the four-arm SD1.5 bank on SDXL at that rate would
have taken about seven hours, which is why SDXL keeps the main arm only.

### 2.3 Measurement and audit labels

The automatic counter is YOLO11x (COCO classes) applied to every image in one detection
pass; counts at confidence thresholds 0.15, 0.25 and 0.5 are read from the same boxes, and
0.25 is the primary threshold throughout. Counts are *measurements*, not a gold standard, so
a 400-image sample is audited against human reference labels.

**Labeling protocol.** Images are sampled evenly over the seven requested counts from the
**main arm only**, 200 per model (400 total): 28–29 images per requested count per model
(56–58 per N when pooled), drawn round-robin over categories from the deterministic
lowest 2–3 seeds of each prompt. The labels were counted by **one human annotator**
(a team member) blind to the requested count: the blind contact sheets show only an image
id and the category, never the number that was asked for, and the sample order is
shuffled so N cannot be inferred from position. The count recorded is the number of distinct
visible instances of the requested category; a cut fruit counts as one instance per
visible piece, and a partially occluded or frame-cut instance counts if it is
identifiable. Two images first recorded as "3.5" were counted as 4. The ten images with
the largest disagreement between the human, AI and detector counts were re-checked by the
annotator and kept; several are blurry or merged renders where any count is uncertain. There is no
second human annotator, so there is no inter-human kappa and no adjudication; the
proposal's criterion of ≥400 human-labelled images with two annotators, inter-human
κ ≥ 0.6 and documented adjudication is only **partly met** (the 400 human labels exist;
the second annotator and κ do not).

An earlier AI-generated label set on the same 400 images (`results/labels/labels.csv`,
annotator A) is kept for comparison only. Against the human labels it agrees exactly on
0.57 of images and within one object on 0.82, with a quadratic-weighted κ of 0.92 and a
mean AI-minus-human difference of −0.09 objects; exact agreement falls from 0.86 at N = 2
to 0.34 at N = 10 (`results/study/audit/human_vs_ai.json`). The AI labels track the human
means closely but are not a substitute for per-image human counts.

The 400 labels audit the detector's bias and response curve on these main-arm images,
and check whether the accuracy trend survives a reference that is not the detector. They
cannot validate RQ4 (interventions), ICC, reachability or success@k.

### 2.4 Statistics

- **Response curve:** OLS slope of prompt-mean count on N with a 95% prompt-cluster
  bootstrap (2,000 resamples, resampling prompts within model × N), reported per model on
  the full main arm. On the audited subset, the same OLS slope is computed from the per-N
  mean count (each N weighted equally) for the detector and for the human reference labels;
  the label-minus-detector slope difference is paired by prompt cluster. The proposal
  planned a negative-binomial mixed model with a prompt random intercept; we fit OLS on
  prompt means instead (section 7.1).
- **Variance decomposition:** one-way random-effects ICC(1) of the count within prompt,
  computed per requested count with ANOVA variance components (unbalanced-group form).
  Pooled ICC is also reported but is inflated by the N trend and is not the main
  decomposition. Confidence intervals are 95% prompt-cluster bootstraps. "Stable wrong
  mode" is the fraction of prompts whose most frequent counted value is a wrong value with
  probability at least 0.5.
- **Reachability and success@k:** a prompt is "reachable" if at least one of its seeds is
  exact. Sampled budgets differ (SD1.5 k = 16, SDXL k = 8), so we also report a matched
  budget of k = 8 using the first eight seeds of each prompt (all eight for SDXL) and, for
  SD1.5, the expected reachability under a uniformly random 8-subset (the average over all
  8-subsets, computed hypergeometrically). Reachability CIs are Wilson 95% intervals over
  prompts; subset-average and success@k CIs are prompt-cluster bootstraps.
- **0/n upper bounds:** a 0/16 prompt is not proof of impossibility. We report the exact
  one-sided 95% Clopper-Pearson upper bound on its per-prompt per-seed success probability
  p: `p_upper = 1 - 0.05^(1/n)`, which gives **17.1%** (17.075%) for 0/16 and **31.2%**
  (31.234%) for 0/8. These are upper confidence bounds on p for that prompt; they are not
  hard upper bounds, and they are not the fraction of prompts that are reachable.
- **Held-out check:** for SD1.5 (16 seeds) the first eight seeds are the training half and
  the last eight are untouched. Held-out success@k is the average over prompts of the
  hypergeometric probability of at least one exact image in k draws without replacement
  from the 8 test seeds; it uses only the untouched half, with no Laplace smoothing and
  no extrapolation from the training-half success rate. SDXL has eight seeds per prompt
  and no such split, so its held-out block is empty.
- **Interventions:** paired contrasts against the reference cell, paired on category × N,
  with a 95% prompt-level bootstrap. The reference cell has k = 16 seeds and intervention
  cells k = 8, so all probabilities are per generated image. All 21 contrasts (7 pooled
  level contrasts plus 14 per-N contrasts) are exploratory; no multiplicity correction is
  applied. The "joint effectiveness" rule (both the exact-rate and mean-count CIs exclude
  zero) is a post-hoc heuristic chosen after looking at the results, not a requirement of
  the proposal.
- **Cost:** images per success = 1 / exact rate. This is a marginal expected number of
  generated images per exact image for the arm under its empirical per-image success
  rate, not a per-prompt expected stopping time. The decision rule applies a post-hoc 2×
  exact-rate factor; it can keep retry even when an alternative has fewer images per
  success.

---

## 3. What the detector is worth (TA-1)

### 3.1 What was labelled

400 images were sampled evenly over the seven requested counts from the main arm of both
models: 200 SD1.5 and 200 SDXL, 28–29 per requested count per model (56–58 per N pooled),
with categories taken round-robin. Each prompt contributes its deterministic lowest 2–3
seeds. The labels are **human counts** from one annotator blind to N (section 2.3); there
is no second human annotator, no inter-human kappa and no adjudication. The labels audit the
detector's bias and response curve on these main-arm images and check whether the
accuracy N-trend survives a reference that is not the detector; they cannot validate RQ4,
ICC, reachability or success@k.

### 3.2 The detector drifts with the count, especially at the top

| N | images | agreement | YOLO exact | human exact | bias [95% CI] | MAE [95% CI] | κ | weighted κ |
|---|---|---|---|---|---|---|---|---|
| 2 | 56 | 0.80 | 0.75 | 0.73 | −0.11 [−0.33, 0.11] | 0.29 [0.12, 0.47] | 0.49 | 0.64 |
| 3 | 56 | 0.70 | 0.27 | 0.21 | +0.07 [−0.09, 0.26] | 0.36 [0.20, 0.54] | 0.66 | 0.93 |
| 4 | 56 | 0.61 | 0.39 | 0.41 | −0.50 [−0.96, −0.09] | 0.79 [0.46, 1.18] | 0.59 | 0.90 |
| 5 | 58 | 0.66 | 0.36 | 0.21 | −0.60 [−1.58, 0.09] | 1.05 [0.42, 1.97] | 0.55 | 0.31 |
| 6 | 58 | 0.50 | 0.17 | 0.26 | −1.31 [−3.28, −0.12] | 1.90 [0.72, 3.88] | 0.45 | 0.45 |
| 8 | 58 | 0.34 | 0.16 | 0.12 | −0.79 [−1.97, 0.22] | 2.00 [1.21, 2.93] | 0.28 | 0.75 |
| 10 | 58 | 0.34 | 0.12 | 0.07 | −2.74 [−5.07, −0.92] | 3.33 [1.66, 5.51] | 0.50 | 0.68 |

"signed bias" is YOLO minus the human count; "agreement" is the fraction of audited
images on which the detector count equals the reference count. All intervals are 95%
prompt-cluster bootstraps over `(model, prompt_id)` clusters within model × N.

The signed bias is **not strictly monotone**: it is slightly positive at N = 3 and
shrinks again from N = 6 to N = 8, while MAE rises monotonically from 0.29 to 3.33
objects. At N = 2 the detector's signed error
averages −0.11 objects and it agrees exactly with the human count on 80% of audited
images; the YOLO exact-count rate there is 0.75 and the human exact rate 0.73, so the 80%
is **agreement, not exact-count accuracy**. At N = 10 the bias averages −2.74 objects, MAE
is 3.33, and exact agreement is 34% (YOLO exact rate 0.12, human exact rate 0.07); the 34%
is again agreement, not exact rate. Over all 400 audited images, detector–human agreement
is 0.5625 (95% CI 0.514–0.614), signed bias −0.865 (−1.336 to −0.464) and MAE 1.40
(1.04–1.84).

The detector's bias is similar across the two models on descriptive splits: exact
agreement 0.54 on SD1.5 against 0.58 on SDXL, mean signed bias −0.87 against −0.86
objects. This is not a formal model×N test (no cluster CIs are reported for those splits),
but it does not suggest that the drift is specific to one generator's image style.

Agreement and κ are reported for completeness. Cohen's κ on "is this image exact" is
0.608 (95% CI 0.524–0.686) and the quadratic-weighted κ on the counts is 0.743
(0.623–0.871). These are **detector–human agreement**, not inter-human kappa, and they
should not be read as a correction of the headline results: when almost no image is
exactly right at high N, "both raters agree it is wrong" carries little information, and
the per-N κ is unstable (0.49 at N = 2, 0.55 at N = 5, 0.28 at N = 8, 0.50 at N = 10).
That is why the paired difference and the slope comparison carry the argument instead
of κ.

As a sensitivity check only, a crude additive per-N bias correction applied to the
detector counts of the 2,400 unlabelled images moves overall exact rate from 0.2296 to
0.2171, a difference of −0.0125 (95% CI −0.0351 to 0.0104); the N-slope of exact rate
changes from −0.0628 to −0.0596 and keeps its direction. This correction is not applied
to any headline number.

![Detector exact-count rate against human reference labels by requested count](figures/judge_vs_human_by_n.png)

![Detector bias against the human count by requested count](figures/judge_bias_by_n.png)

![Judge–reference agreement and kappa by requested count](figures/agreement_by_n.png)

The first two figures show the detector and the human labels on the same 400
images; the third shows exact agreement and both κ values by N. Interval bars are 95%
prompt-cluster bootstrap intervals; the κ lines are point estimates.

### 3.3 What that does and does not change

**The accuracy trend survives.** Measuring exact-count accuracy with the detector and
with the human labels gives the same direction. The overall paired difference in exact
rate (judge minus reference) is 0.030 (95% CI −0.010 to 0.072). Per N the interval
includes zero except at N = 5, where YOLO's exact rate is higher than the human one
(+0.155, 0.035 to 0.288), and it touches zero at N = 6 (−0.183 to 0.000). Fitting exact
rate on N gives a slope of −0.0605 (95% CI −0.0765 to −0.0426) for the detector and
−0.0615 (−0.0756 to −0.0461) for the human labels; the judge-minus-reference slope
difference is +0.0009 (95% CI −0.0129 to 0.0163), which includes zero. Both directions are decreasing. The statement "exact
accuracy falls as N grows" is therefore not an artefact of the instrument on this subset.
The trend direction also holds at confidence thresholds 0.15 and 0.5 (Appendix A).

**The response-curve slope does not survive as a YOLO-only statement.** Mean counted
objects is different. On the audited subset the human mean at N = 10 is **11.66** objects
for SD1.5 against the detector's **8.76**, and **14.69** for SDXL against **12.10**. Over the
seven counts, the human means rise at 1.242 objects per requested object for SD1.5
(detector 0.927) and 1.519 for SDXL (detector 1.241). The paired label-minus-detector
slope difference is +0.315 (95% CI 0.027 to 0.684) for SD1.5 and +0.278 (95% CI 0.061 to
0.584) for SDXL; both exclude zero at the primary threshold. The detector therefore
understates the response at high N. On SD1.5, however, the human-label slope interval
(0.890 to 1.728) includes 1, so we do not claim significant overshoot there: the human
labels are compatible with a one-to-one response, whereas the YOLO-only curve suggests
saturation near eight. On SDXL the human-label interval (1.159 to 2.005) excludes 1 and
supports overshoot. The earlier AI labels gave almost the same means (11.69 and 14.62 at
N = 10), so this conclusion does not depend on which of the two label sets is used. Thus the claim that the model
"saturates around eight objects" is an instrument effect for SD1.5, and the estimated
response slope depends on which instrument is used.

**Threshold dependence.** The label-detector slope difference excludes zero at the
primary threshold 0.25 and at 0.5, but includes zero at 0.15: SD1.5 +0.165
(−0.068 to 0.434) and SDXL +0.155 (−0.006 to 0.374) at 0.15, against +0.315
(0.027–0.684) and +0.278 (0.061–0.584) at 0.25. The response-curve bias is therefore
robust at the primary threshold and at 0.5, but threshold-dependent; the full sensitivity
table is Appendix A.

**Agreement with the audit does not correct the headline results.** The 400 labels are
human counts from one annotator; there is no second human annotator and no inter-human κ.
The audit bounds the detector here and is not used to correct any headline number.

![Mean count and exact-count rate: YOLO vs human reference labels](figures/human_overlay.png)

The left panel shows that for SD1.5 YOLO's mean line bends over after N = 6 while the
human means keep climbing; for SDXL both lines rise, with the reference labels
higher at N = 10. The right panel shows that the reference exact-rate line follows YOLO's
declining trend, which is the trend the accuracy claim rests on.

---

## 4. Results: is it the prompt or the dice roll?

### 4.1 The number is read, but the count is dispersed (RQ1)

SD1.5 on the main arm (70 prompts, 16 seeds each) gives a full-bank YOLO response slope of
**0.89 (95% CI 0.70–1.10)** counted objects per requested object. SDXL on the same prompt
grid (70 prompts, k = 8) gives **1.28 (95% CI 1.06–1.53)**. These are detector slopes.
The audited 200-image-per-model subset changes the estimate: the human-label slope
is **1.24 (0.89–1.73)** on SD1.5 against the detector's **0.93 (0.67–1.20)** on the same
images, and **1.52 (1.16–2.00)** on SDXL against the detector's **1.24 (1.00–1.51)**. The
paired label-minus-detector slope difference is **+0.31 (0.03–0.68)** on SD1.5 and
**+0.28 (0.06–0.58)** on SDXL. So the full-bank YOLO slope of 0.89 is not an unqualified
headline: the detector understates the slope, the SD1.5 reference slope CI includes 1 (no
significant overshoot), and the apparent saturation in YOLO is instrument-dependent. The
comparison across thresholds is in Appendix A: the reliability slopes and the accuracy
trend directions hold at 0.15/0.25/0.5, but the magnitude of the SD1.5 slope changes
(1.016 at 0.15, 0.891 at 0.25, 0.695 at 0.5); the label-detector slope difference is
robust at 0.25 and 0.5 and includes 0 at 0.15.

**H1 was sublinear/saturating, not slope = 0.** The proposal's H1 predicted that
E[counted | N] grows sublinearly and saturates, with a slope well below 1 especially for
N ≥ 6. We do not find a strongly sublinear response on SD1.5 at these counts: both the
full-bank YOLO slope and the human-label slope include 1 at the primary threshold.
On SDXL the full-bank YOLO slope and the reference-label slope are above 1. The H1
sublinear/saturating prediction is therefore not supported at the primary threshold; H1
did not predict a slope of zero, and we do not report one.

The dispersion is the finding. At N = 10 on SD1.5, the *mean* under YOLO is 8.71, within
1.3 objects of the request, while only 9% of individual images hit it (exact rate
0.0875). That "within 1.3" statement is **YOLO/SD1.5 only**: on the audited subset the
human mean at N = 10 is 11.66 (1.66 above the request), and SDXL's YOLO mean
is 12.42 (2.42 above). Even setting aside the instrument's mean, the per-image spread is
large (SD 5.2 at N = 8 and N = 10 on SD1.5), so an accuracy number alone says little
about whether the model "knows" the number. The practical question is how many samples
are needed for one exact image, which success@k and images per success answer.

| N | prompts | seeds | E[counted] | SD | exact rate | reachable | never reachable |
|---|---|---|---|---|---|---|---|
| 2 | 10 | 16 | 2.18 | 1.01 | 0.61 | 1.00 | 0.00 |
| 3 | 10 | 16 | 3.11 | 1.28 | 0.38 | 1.00 | 0.00 |
| 4 | 10 | 16 | 3.82 | 1.84 | 0.30 | 0.90 | 0.10 |
| 5 | 10 | 16 | 5.23 | 2.63 | 0.24 | 1.00 | 0.00 |
| 6 | 10 | 16 | 6.28 | 3.59 | 0.16 | 0.90 | 0.10 |
| 8 | 10 | 16 | 8.49 | 5.23 | 0.09 | 0.80 | 0.20 |
| 10 | 10 | 16 | 8.71 | 5.20 | 0.09 | 0.80 | 0.20 |

SD1.5 main arm, YOLO at the primary threshold. "Reachable" is the fraction of prompts
with at least one exact image among the 16 seeds.

![Number-response curve on the main arm](figures/response_curve.png)

Points are per-N means; error bars are **±1 SD across images (not confidence
intervals)**. The legend slopes are OLS fits of prompt-mean count on N; the stars are
human-label means on the 400-image audit subset (200 per model).

### 4.1b SDXL repeats the pattern and overshoots

SDXL on the same prompt grid (k = 8) gives a steeper full-bank YOLO response: **1.28
counted objects per requested object (95% CI 1.06–1.53)**, and the human-label
slope on the audited subset is **1.52 (1.16–2.00)**. Its exact accuracy is better at low
counts (0.74 at N = 2 against SD1.5's 0.61) and barely better at the top (0.12 against
0.09 under YOLO). At N = 10 under YOLO its mean is 12.42; on the audited subset the
human mean is 14.69. At these counts, SDXL's error is not under-drawing but
over-drawing.

Reachability is measured on different budgets: SDXL has k = 8 seeds per prompt, so its
sampled reachability is **0.829 (95% CI 0.724–0.899)** at k = 8, against SD1.5's
**0.914 (0.825–0.960)** at k = 16. That is not a like-for-like comparison. At the matched
budget k = 8 the first-8 reachability is **0.829 (0.724–0.899)** for both models, and
SD1.5's average over all 8-subsets is **0.783 (0.712–0.848)**; per-N matched values can go
either way (at N = 8, SD1.5's first-8 reachability is 0.60 against SDXL's 0.80). SDXL's
lower sampled figure largely reflects its smaller seed budget, so the matched k = 8
numbers are the comparison to use.

| N | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| SDXL E[counted] | 2.24 | 3.10 | 4.54 | 5.49 | 7.05 | 9.49 | 12.42 |
| SDXL exact rate | 0.74 | 0.48 | 0.36 | 0.20 | 0.16 | 0.14 | 0.12 |
| SDXL never reachable (k = 8) | 0.00 | 0.10 | 0.00 | 0.10 | 0.40 | 0.20 | 0.40 |

The SDXL per-N ICC point estimates are mostly small and every CI includes zero
(section 4.2); we do not conclude that SDXL's error is purely seed-driven or that its
between-prompt variance is zero.

### 4.2 Most of the error is the die at small counts, more of it is the prompt at N = 6–8 (RQ2)

The pooled ICC for SD1.5 is 0.492 (95% CI 0.398–0.566) and for SDXL 0.423 (0.279–0.567),
but those numbers are inflated by pooling counts whose means differ by construction (the
N trend itself counts as between-prompt variance). The honest decomposition is the
within-count one:

| N | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| SD1.5 ICC [95% CI] | 0.249 [−0.021, 0.327] | 0.109 [−0.030, 0.227] | 0.033 [−0.046, 0.189] | 0.136 [0.015, 0.265] | 0.330 [0.114, 0.394] | 0.315 [0.027, 0.407] | 0.237 [0.037, 0.375] |
| SDXL ICC [95% CI] | 0.190 [−0.060, 0.238] | −0.074 [−0.115, 0.011] | 0.054 [−0.044, 0.216] | −0.021 [−0.100, 0.080] | 0.023 [−0.055, 0.220] | 0.112 [−0.083, 0.183] | 0.226 [−0.022, 0.438] |

On SD1.5 the within-count ICC point estimates are small at N = 2–5 (0.03–0.25) and rise
to 0.33 and 0.32 at N = 6 and N = 8, with CIs above zero at N = 5–10 (at N = 2, 3 and 4
the CIs include zero). At N = 6–8 roughly a third of the count variance is between
prompts. On SDXL the per-N point estimates range from −0.074 to 0.226, are mostly small,
and **every CI includes zero** (N = 10 is 0.226 [−0.022, 0.438]). We cannot say that
SDXL's error is "seed-driven throughout", nor that its between-prompt variance is exactly
zero; the data simply do not distinguish it from zero at these sample sizes.

A stable wrong answer is uncommon: 4.3% of SD1.5 prompts and 12.9% of SDXL prompts have a
single wrong count as their most frequent value with probability at least 0.5. The two
failure modes are therefore not a clean "one stable wrong answer" versus "noise"
dichotomy; they are ends of a continuum that shifts with N.

![ICC by requested count](figures/icc_by_n.png)

Bars are 95% prompt-cluster bootstrap CIs, resampling prompts within model × N.

### 4.3 Resampling works, up to a price (RQ3)

91.4% (95% CI 82.5–96.0) of SD1.5 prompts succeed at least once in 16 seeds, and 82.9%
(72.4–89.9) of SDXL prompts succeed at least once in their 8 seeds. Because the seed
budgets differ, the directly comparable numbers are the matched k = 8 ones: first-8
reachability is 82.9% (72.4–89.9) for both models, while SD1.5's average over all
8-subsets is 78.3% (71.2–84.8). Per requested count:

| N | SD1.5 reachable (k = 16) | SD1.5 never reachable (k = 16) | SDXL reachable (k = 8) | SDXL never reachable (k = 8) |
|---|---|---|---|---|
| 2 | 1.00 | 0.00 | 1.00 | 0.00 |
| 3 | 1.00 | 0.00 | 0.90 | 0.10 |
| 4 | 0.90 | 0.10 | 1.00 | 0.00 |
| 5 | 1.00 | 0.00 | 0.90 | 0.10 |
| 6 | 0.90 | 0.10 | 0.60 | 0.40 |
| 8 | 0.80 | 0.20 | 0.80 | 0.20 |
| 10 | 0.80 | 0.20 | 0.60 | 0.40 |

At the matched budget k = 8, using the first eight seeds of each prompt (all eight for
SDXL):

| N | SD1.5 first-8 reachable | SD1.5 average over all 8-subsets | SDXL first-8 reachable |
|---|---|---|---|
| 2 | 1.00 | 0.995 | 1.00 |
| 3 | 1.00 | 0.967 | 0.90 |
| 4 | 0.90 | 0.862 | 1.00 |
| 5 | 0.80 | 0.863 | 0.90 |
| 6 | 0.90 | 0.735 | 0.60 |
| 8 | 0.60 | 0.529 | 0.80 |
| 10 | 0.60 | 0.533 | 0.60 |

A prompt with no exact image in its sampled seeds is not proven impossible. For 0
successes in n seeds, the exact one-sided 95% Clopper-Pearson upper bound on the
per-prompt per-seed success probability p is 1 − 0.05^(1/n): **17.1%** (17.075%) after
0/16 and **31.2%** (31.234%) after 0/8. These are confidence bounds on p, not hard upper
bounds on p, and they are not the fraction of prompts that are reachable; 0/16 is not
proof that the prompt can never succeed. It is an operational marker: at N = 8 and
N = 10, 20% of SD1.5 prompts have no exact image in 16 seeds; at N = 6 and N = 10, 40% of
SDXL prompts have none in 8 seeds.

Held-out success@k uses only the untouched last eight seeds of each SD1.5 prompt.
In-sample success@8 (all 16 seeds) is 0.995 at N = 2 and 0.533 at N = 10. The held-out
numbers (SDXL has no split) are:

| N | held-out success@4 [95% CI] | held-out success@8 [95% CI] |
|---|---|---|
| 2 | 0.967 [0.920, 0.996] | 1.000 [1.000, 1.000] |
| 3 | 0.909 [0.799, 0.981] | 1.000 [1.000, 1.000] |
| 4 | 0.686 [0.450, 0.886] | 0.800 [0.500, 1.000] |
| 5 | 0.570 [0.349, 0.771] | 0.800 [0.500, 1.000] |
| 6 | 0.414 [0.193, 0.643] | 0.600 [0.300, 0.900] |
| 8 | 0.200 [0.050, 0.350] | 0.400 [0.100, 0.700] |
| 10 | 0.279 [0.100, 0.457] | 0.500 [0.200, 0.800] |

For example, at N = 8 held-out success@8 is 0.400 (0.100–0.700), and at N = 10 it is
0.500 (0.200–0.800). The held-out and in-sample curves are not the same estimand: the
former uses only the untouched test half, the latter all seeds; neither extrapolates a
training-half rate.

The marginal images-per-success (1 / exact rate, the expected number of generated images
per exact image at the arm's empirical per-image rate, not a per-prompt expected stopping
time) is 1.6 at N = 2, 4.1 at N = 5 and 11.4 at N = 10 on SD1.5. At N ≥ 8 a fifth of
SD1.5 prompts have no observed success in 16 seeds, so part of every resampling budget is
spent on prompts with no observed success; the 0/n confidence bounds above quantify the
residual chance but do not make those prompts known successes.

![Reachability at sampled and matched seed budgets](figures/reachability.png)

Left: sampled seeds per prompt (SD1.5 k = 16, SDXL k = 8). Right: matched budget k = 8
(first eight seeds for both models, plus SD1.5 average over all 8-subsets). Error bars are
95% Wilson intervals over prompts (left) and Wilson or prompt-bootstrap intervals
(right). The footnote gives the per-prompt p upper confidence bound, not a reachability
fraction.

![In-sample and held-out success@k](figures/success_at_k.png)

Left: in-sample success@k on all seeds (SD1.5 k = 16, SDXL k = 8). Right: held-out
success@k for SD1.5 on the untouched last eight seeds (8/8 split); SDXL has eight seeds
per prompt and no held-out split, so it is not shown on the right.

---

## 5. Results: do prompt changes help? (TA-2, RQ4)

### 5.1 What the prompts actually change

Prompt-side remedies were run **only on SD1.5 and only at N = 4 and N = 8**. Each
intervention is paired against the reference cell (numeral, plain table, no layout) at the
same category and requested count, with a prompt-level bootstrap. The reference cell has
k = 16 seeds and intervention cells have k = 8; all probabilities are per generated
image. Every contrast is measured with **YOLO counts only**: the human audit labels cover
only the main arm, so RQ4 is not label-audited and we cannot separate a change in the
generator's true count from a change in the detector's count. The realistic scene for cars
also contains "other cars in the background", a prompt-level confound that cell inherits.

All 21 contrasts (7 pooled level contrasts plus 14 per-N contrasts) are exploratory, and
**no multiplicity correction** is applied. The two "CI excludes 0" columns show which
intervals exclude zero; the final column applies our post-hoc joint effectiveness
heuristic (both exact-rate and mean-count CIs exclude zero), chosen after looking at these
results.

| family | level | N | exact Δ [95% CI] | count Δ [95% CI] | exact CI ≠ 0 | count CI ≠ 0 | jointly effective |
|---|---|---|---|---|---|---|---|
| phrasing | word | pooled | +0.003 [−0.069, +0.072] | −0.07 [−0.66, +0.49] | no | no | no |
| phrasing | word | 4 | −0.025 [−0.138, +0.081] | +0.38 [−0.39, +1.12] | no | no | no |
| phrasing | word | 8 | +0.031 [−0.056, +0.113] | −0.51 [−1.35, +0.22] | no | no | no |
| phrasing | explicit | pooled | −0.003 [−0.062, +0.059] | +1.40 [+0.49, +2.42] | no | yes | no |
| phrasing | explicit | 4 | −0.013 [−0.062, +0.037] | +1.02 [+0.42, +1.82] | no | yes | no |
| phrasing | explicit | 8 | +0.006 [−0.100, +0.113] | +1.77 [+0.02, +3.67] | no | yes | no |
| phrasing | collection | pooled | −0.028 [−0.069, +0.013] | −0.17 [−0.74, +0.35] | no | no | no |
| phrasing | collection | 4 | −0.013 [−0.069, +0.050] | +0.02 [−0.51, +0.52] | no | no | no |
| phrasing | collection | 8 | −0.044 [−0.094, +0.000] | −0.35 [−1.34, +0.51] | no | no | no |
| phrasing | casual | pooled | −0.053 [−0.103, +0.000] | +0.82 [+0.07, +1.60] | no | yes | no |
| phrasing | casual | 4 | −0.100 [−0.169, −0.025] | +0.68 [−0.05, +1.46] | yes | no | no |
| phrasing | casual | 8 | −0.006 [−0.062, +0.056] | +0.95 [−0.38, +2.24] | no | no | no |
| scene | cluttered | pooled | −0.003 [−0.075, +0.078] | −1.37 [−2.47, −0.43] | no | yes | no |
| scene | cluttered | 4 | +0.013 [−0.106, +0.138] | −0.09 [−0.70, +0.39] | no | no | no |
| scene | cluttered | 8 | −0.019 [−0.094, +0.075] | −2.64 [−4.52, −1.14] | no | yes | no |
| scene | realistic | pooled | +0.009 [−0.075, +0.097] | −0.91 [−2.49, +0.41] | no | no | no |
| scene | realistic | 4 | −0.013 [−0.131, +0.131] | +0.18 [−0.61, +1.05] | no | no | no |
| scene | realistic | 8 | +0.031 [−0.075, +0.138] | −2.00 [−4.87, +0.44] | no | no | no |
| layout | row | pooled | −0.053 [−0.113, +0.016] | +0.94 [−0.17, +2.00] | no | no | no |
| layout | row | 4 | −0.025 [−0.125, +0.087] | +1.89 [+0.39, +3.63] | no | yes | no |
| layout | row | 8 | −0.081 [−0.150, −0.025] | −0.01 [−1.28, +1.05] | yes | no | no |

At the primary threshold **no level meets the joint effectiveness rule**. The specific
contrasts whose CIs exclude zero are: for count, explicit (pooled, N = 4 and N = 8),
cluttered (pooled and N = 8), casual (pooled only), and row (N = 4 only); for exact rate,
only casual at N = 4 and row at N = 8, both negative. In particular, the **casual pooled
exact CI is [−0.103, +0.000] and includes zero**; it does not exclude zero. The casual
N = 4 exact contrast is −0.100 [−0.169, −0.025], whose mean-count CI [−0.05, +1.46]
includes zero. The row N = 8 exact contrast is −0.081 [−0.150, −0.025], whose mean-count
CI [−1.28, +1.05] includes zero. No tested level has a positive exact-rate contrast whose
CI excludes zero, and none has both intervals excluding zero at 0.25.

What the table shows, with those caveats:

- **Explicit "exactly N" raises the YOLO count, not exact rate.** The pooled count contrast
  is +1.40 objects [+0.49, +2.42], +1.02 [+0.42, +1.82] at N = 4 and +1.77 [+0.02, +3.67]
  at N = 8, while exact rate is unchanged (pooled −0.003 [−0.062, +0.059]; N = 8 +0.006
  [−0.100, +0.113]). The count effect also excludes zero at confidence 0.5 (+0.93
  [+0.26, +1.68] pooled). It is exploratory and YOLO-only.
- **A cluttered scene lowers the YOLO count, not exact rate.** The pooled count contrast
  is −1.37 objects [−2.47, −0.43], and −2.64 [−4.52, −1.14] at N = 8; exact rate is not
  distinguishable from zero. Because RQ4 has YOLO counts only, we cannot tell whether the
  generator drew fewer objects, the detector missed/merged more of them, or both; the
  cluttered prompt also adds other objects around the target. We do not attribute this to
  the generator.
- **Casual phrasing is not a robust harm.** At 0.25 its pooled exact contrast is −0.053
  [−0.103, +0.000] (includes 0), while its pooled count contrast is +0.82 [+0.07, +1.60]
  (excludes 0); the joint rule is not met. At confidence 0.15 the pooled casual contrast
  does meet the joint heuristic (exact −0.091 [−0.147, −0.034], count +1.234
  [+0.419, +2.059]), but at 0.5 neither CI excludes zero (exact −0.025 [−0.075, +0.031],
  count +0.19 [−0.56, +0.98]). The effect is threshold-dependent, so we state it as
  not robust rather than adopting it.
- **The row hint is not neutral in these cells.** At N = 4 it raises the count by +1.89
  [+0.39, +3.63]; at N = 8 the exact-rate contrast is −0.081 [−0.150, −0.025] (an
  8.1-point lower exact rate) while the mean-count CI includes zero. The pooled intervals
  both include zero. A layout instruction moves the YOLO count or exact rate in some cells
  and does not raise exact rate anywhere in the table; the cells are exploratory.

The practical reading is limited to what was tested: in these SD1.5 N = 4 and N = 8
cells, prompt wording moves the YOLO-measured count distribution, and we do not find a
prompt-side change that raises exact rate. Prompt-side remedies were not tested at other
N or on SDXL, and the absence of a label audit means the generator/detector split is
unknown.

![Exact-count accuracy by phrasing template](figures/interventions_exact_rate.png)

![Mean counted objects by phrasing template](figures/interventions_mean_count.png)

![Scene complexity at N = 4 and N = 8](figures/scene_effect.png)

The phrasing figures show the SD1.5 reference and four extra templates, with SDXL's
reference curve alongside (SDXL remedies were not run). The scene figure shows SD1.5
remedies only.

### 5.2 Do the interventions beat retrying?

Under the post-hoc 2× exact-rate heuristic, no tested prompt-side alternative is
recommended. The retry and best-alternative costs are separate:

- At N = 4, retry has exact rate 0.300 and 3.3 images per success; the best alternative
  (cluttered scene) has 0.3125 and 3.2 images per success. The alternative is slightly
  cheaper in marginal images per success, but its exact rate is 1.04× retry, below the 2×
  factor, so the heuristic keeps retry.
- At N = 8, retry has exact rate 0.09375 and 10.7 images per success; word phrasing and
  the realistic scene are tied at 0.125 and 8.0 images per success (the decision table
  reports word). The best alternative is cheaper in marginal images per success, but its
  exact rate is 1.33× retry, below 2×, so the heuristic keeps retry.

The 2× heuristic therefore keeps retry even though the alternatives have fewer images per
success in both tested cells: that outcome follows from the non-cost-minimising factor,
not from retry being cheaper. Only SD1.5 at N = 4 and N = 8 were tested; all other
model × N cells have no prompt-side remedy data and are marked "not tested" in section 6.

---

## 6. A decision rule with numbers

Both the joint effectiveness rule in section 5 and the 2× recommendation factor here are
**post-hoc heuristics** chosen after looking at the results; neither was specified in the
original proposal, and no multiplicity correction is applied. The rule we can defend with
these data is deliberately conservative:

> Retry the same prompt while its observed per-image success rate makes the spend
> worthwhile. If a prompt has no exact image in 16 tries, stop retrying it as an
> operational heuristic: the exact one-sided 95% Clopper-Pearson upper confidence bound
> on its per-prompt per-seed success probability is 17.1% (31.2% after 0/8). That is an
> upper confidence bound, not a hard bound and not proof that no seed can succeed, nor a
> fraction of prompts. Under the post-hoc 2× exact-rate heuristic no prompt-side remedy
> tested in these data (SD1.5 at N = 4 and N = 8 only) is recommended; the best
> alternatives are slightly cheaper in marginal images per success, and untested cells
> were not tested.

| model | N | tested? | retry exact | retry images/success | best alternative | best-alt exact | best-alt images/success | recommendation under 2× heuristic |
|---|---|---|---|---|---|---|---|---|
| sd15 | 2 | no | 0.61 | 1.6 | not tested | – | – | not tested; retry is the reference |
| sd15 | 3 | no | 0.38 | 2.6 | not tested | – | – | not tested; retry is the reference |
| sd15 | 4 | yes | 0.30 | 3.3 | change scene (cluttered) | 0.31 | 3.2 | keep retry (1.04×, below 2×; alternative cheaper 3.2 vs 3.3) |
| sd15 | 5 | no | 0.24 | 4.1 | not tested | – | – | not tested; retry is the reference |
| sd15 | 6 | no | 0.16 | 6.2 | not tested | – | – | not tested; retry is the reference |
| sd15 | 8 | yes | 0.09 | 10.7 | rephrase (word) | 0.12 | 8.0 | keep retry (1.33×, below 2×; alternative cheaper 8.0 vs 10.7) |
| sd15 | 10 | no | 0.09 | 11.4 | not tested | – | – | not tested; retry is the reference |
| sdxl | 2 | no | 0.74 | 1.4 | not tested | – | – | not tested; retry is the reference |
| sdxl | 3 | no | 0.47 | 2.1 | not tested | – | – | not tested; retry is the reference |
| sdxl | 4 | no | 0.36 | 2.8 | not tested | – | – | not tested; retry is the reference |
| sdxl | 5 | no | 0.20 | 5.0 | not tested | – | – | not tested; retry is the reference |
| sdxl | 6 | no | 0.16 | 6.2 | not tested | – | – | not tested; retry is the reference |
| sdxl | 8 | no | 0.14 | 7.3 | not tested | – | – | not tested; retry is the reference |
| sdxl | 10 | no | 0.12 | 8.0 | not tested | – | – | not tested; retry is the reference |

Prompt-side remedies (rephrase, change scene, layout) were run only on SD1.5 at N = 4
and N = 8. Every other row is marked `tested? = no`: retry is the reference there and no
alternative comparison is claimed. "Images/success" is 1 / exact rate, a **marginal**
images-per-success figure (not a per-prompt expected number of draws); lower is cheaper.
Two numbers make the rule operational. First, the marginal images per success for retrying
on SD1.5 is 1.6 at N = 2, 3.3 at N = 4, 6.2 at N = 6, 10.7 at N = 8 and 11.4 at N = 10;
on SDXL it runs from 1.4 at N = 2 to 8.0 at N = 10. Second, the fraction of prompts with
no observed success in their sampled seeds: 20% of SD1.5 prompts at N = 8 and N = 10
(k = 16), and 40% of SDXL prompts at N = 6 and N = 10 (k = 8). The per-prompt p upper
confidence bounds are 17.1% and 31.2% respectively (section 2.4); they quantify residual
uncertainty but do not turn a 0/n prompt into a known zero. The rule is an operational
heuristic, not a proof of impossibility and not a causal claim about untested cells.

![Cost of each remedy](figures/cost_of_remedies.png)

Images per success (1 / success probability) for the SD1.5 arms at N = 4 and N = 8; the
SDXL panel shows the retry reference only because prompt-side remedies were not tested on
SDXL. Lower is cheaper.

---

## 7. What we do not claim

**Not a bigger benchmark.** 2,800 images, ten COCO classes, two open models, one GPU. The
numbers are not comparable to published counting tables: different sampler, step count and
prompt distribution. Every claim here is a within-run contrast.

**SDXL is a cross-model check, not a replication.** It covers the main arm at k = 8
(560 images); the intervention effects in section 5 are SD1.5 results only. With eight
seeds, a 0/8 prompt has a 31.2% upper confidence bound on its per-prompt per-seed success
probability, against 17.1% for 0/16; those are different budgets and the per-N matched
comparison is in section 4.3.

**The audit has one human annotator.** The 400 labels are human counts from a single
annotator blind to N. There is no second human annotator, no inter-human kappa and no
adjudication, so the proposal's two-annotator / κ ≥ 0.6 / adjudication criterion is only
partly met; the earlier AI labels are a comparison, not a second rater. The 400 labels
come from the main arm only (numeral/plain/no layout), 200 per model, 28–29 per N per
model (56–58 pooled). They audit the detector's bias and response curve on those images;
they **cannot validate RQ4, ICC, reachability or success@k**, and the intervention results
are YOLO-only, so a change in YOLO's count cannot be separated from a change in the
generator's count. The response-curve bias is also threshold-dependent: the label-detector
slope difference excludes 0 at 0.25 and 0.5 but includes 0 at 0.15.

**Counting is itself hard at high N.** At N = 8 and N = 10 the images routinely contain
more than ten instances, some occluded, cut or rendered as a blurred, merged mass. A
human count is uncertain there too, and YOLO makes larger errors, which is visible in the width of the confidence intervals and in the collapse of
Cohen's κ at those strata. The high-N conclusions are therefore about the direction of the
bias, not about a precise object count.

**0/16 is a bound, not a proof.** A never-reachable prompt is one that failed sixteen
times; the exact one-sided 95% Clopper-Pearson upper confidence bound on its per-prompt
per-seed success probability is 17.1% (31.2% for 0/8). It is not a hard upper bound, not
the fraction of prompts reachable, and not proof of impossibility.

**No training, no white-box access, no new generator.** The contribution is the
decomposition, the audit of the automatic counter and the cost-based decision heuristic.

### 7.1 Proposal completion and deviations

The proposal's success criteria and planned analyses were met only in part:

1. **Labels.** The proposal promised ≥400 human-labelled images, two annotators,
   inter-human Cohen's κ ≥ 0.6, documented adjudication and error-type labels; it also
   promised that all headline results would be reported under both the detector and the
   labels. What was done: 400 human labels from a single annotator blind to N, main arm
   only, with an earlier AI label set kept for comparison; there is no second human
   annotator, no inter-human kappa and no adjudication, so the criterion is **partly
   met**. There is **no error anatomy** (no
   omission/merge/occlusion/substitution breakdown), **no all-headline label replication**
   (RQ1–RQ3 are YOLO-based with a main-arm audit sensitivity; RQ4 is YOLO-only because
   labels cover only the main arm), and the labels cannot validate RQ4, ICC, reachability
   or success@k.
2. **Response curve.** The proposal planned a negative-binomial mixed model with a prompt
   random intercept; we fit OLS on prompt means for the full-bank curve and OLS on per-N
   means for the audit-subset curve, with prompt-cluster bootstrap CIs, not a mixed model.
3. **Reachability and success@k.** The proposal planned an 8/8 held-out split and curves
   split by reachable versus unreachable prompts. The held-out 8/8 split is done for
   SD1.5 only; SDXL has eight seeds and no split. **No reachable-vs-unreachable success@k
   split** is reported.
4. **RQ4.** The proposal asked for intercept and slope treatment contrasts. We report
   paired exact-rate and mean-count contrasts against the reference cell, pooled and at
   N = 4 and N = 8 (21 exploratory contrasts, no multiplicity correction), not formal
   intercept/slope treatment models. Only SD1.5 at N = 4 and N = 8 was tested, with YOLO
   counts only; the car realistic prompt's "other cars in the background" is a confound.
5. **Decision rule.** The 2× recommendation factor and the joint effectiveness rule are
   post-hoc heuristics chosen after looking at the results, not specified in the proposal;
   untested cells are marked not tested rather than assigned a retry recommendation.
6. **H1.** The proposal's H1 was a sublinear/saturating response (slope well below 1),
   not slope = 0. At the primary threshold the SD1.5 slopes are compatible with 1 under
   both the full-bank YOLO and the reference labels; SDXL's slopes are above 1. H1 is not
   supported at these counts, with the threshold caveat in Appendix A.

---

## 8. Discussion

The result that surprised us is RQ1. The proposal predicted a strongly sublinear,
saturating response (H1), not a slope of zero. We do not see that on SD1.5 at the primary
threshold: the full-bank YOLO slope is 0.89 (0.70–1.10), and the human-label slope
on the audited subset is 1.24 (0.89–1.73) against the detector's 0.93 (0.67–1.20); both
SD1.5 intervals include 1. SDXL's slopes are above 1. The failure that hurts accuracy is
dispersion: at N = 10 under YOLO on SD1.5 only 9% of images are exact while the mean is
8.71. The human labels put the mean above the request (11.66), which changes the
interpretation of the mean, not the fact of wide dispersion. The practical question is
therefore not only "can the model count" but "how many samples do I need to get one exact
image", which success@k and image-per-success answer.

The second surprise is the instrument dependence the TA asked us to check. On the 400
audited images, YOLO's bias grows from −0.11 objects at N = 2 to −2.74 at N = 10, and the
human labels give higher N = 10 means than the detector (11.66 against 8.76 on
SD1.5; 14.69 against 12.10 on SDXL). The accuracy trend survives the change of instrument
(judge and human N-slopes −0.0605 and −0.0615, difference +0.0009 with CI −0.0129 to
0.0163), but the *slope of the response curve* is instrument-sensitive: the detector
understates it, with a label-minus-detector difference of +0.31 on SD1.5 and +0.28 on
SDXL at the primary threshold. On SD1.5 the reference slope CI includes 1, so we do not
claim overshoot; the reference labels do not show the apparent saturation at eight that
YOLO alone suggests. This is the risk TA-1 described, and it changes the reading of the
response curve. The audit rests on one human annotator, with no second annotator and no
inter-human kappa; an earlier AI label set gives nearly the same means. It bounds the
detector on the main arm, nothing more.

Third, the failure classes are real but not evenly distributed. On SD1.5 the within-count
ICC is small at N = 3–5 and rises to 0.33 and 0.32 at N = 6 and N = 8; on SDXL all per-N
CIs include zero, so we cannot claim the same pattern there. At the sampled budgets 20%
of SD1.5 prompts at N = 8 and N = 10 (16 seeds) and 40% of SDXL prompts at N = 6 and
N = 10 (8 seeds) have no exact image; these prompts are candidates for restructuring
rather than unlimited retrying, but no prompt-side remedy tested here reliably raises
exact rate. The decision rule in section 6 puts the marginal price on both, with the
17.1%/31.2% confidence bounds making clear what is and is not known about never-reached
prompts, and with the 2× rule explicitly labelled a post-hoc heuristic.

---

## 9. Relation to the Investigation Track

The track asks for a documented limitation, an analysis of when and why it fails, and a
practical guideline. This project isolates a known severe failure, then measures the thing
accuracy benchmarks are not designed to measure: whether a wrong count belongs to the
prompt or to the seed. The output is a decomposition, a reachability test, an audit of the
automatic counter against human labels, and a cost-based heuristic for when to
retry and when to restructure. The limitations — a single human annotator with no inter-human kappa
and no error anatomy, YOLO-only interventions at two SD1.5 cells, no mixed model, no
label replication of RQ4, threshold-dependent response-curve bias, and the 0/n bounds —
are part of the result rather than footnotes to it.

---

## 10. Reproducing this report

Create the virtual environment once if needed (`uv venv --python 3.11 .venv`), then run:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
source scripts/_env.sh                    # puts .venv/bin on PATH and keeps caches repo-local
python scripts/download_models.py         # SD1.5 + SDXL weights into .cache/
bash scripts/run_study.sh                 # generate -> judge -> analyse (~4 h on one 8 GB card)

# Build a blind labeling sheet from the run, or from the shipped sample path:
python -m countprobe.label_tool --from-run results/study \
    --sample-out results/labels/sample_blind.csv \
    --out results/labels/sheet.html --total 400 --conf 0.25 --seed 0
python -m countprobe.label_tool --sample results/labels/sample.csv \
    --out results/labels/sheet.html

# Blind sheets used for the human labels (image id + category only, no N):
python scripts/make_blind_sheets.py --sample results/labels/sample.csv \
    --images results/study/images --out results/labels/sheets

# Join raw counts to their sample mappings:
python -m scripts.assemble_labels \
    --raw results/labels/raw_H.csv --sample results/labels/sample.csv \
    --annotator H --out results/labels/labels_human.csv     # human labels (reference)
python -m scripts.assemble_labels \
    --raw results/labels/raw_A.csv --sample results/labels/sample_sd15.csv \
    --raw results/labels/raw_B.csv --sample results/labels/sample_sdxl.csv \
    --annotator A --out results/labels/labels.csv           # earlier AI labels (comparison)

# Analyses at the primary threshold:
python -m countprobe.analyze_reliability --run results/study --conf 0.25 --labels results/labels/labels_human.csv
python -m countprobe.analyze_interventions --run results/study --conf 0.25
python -m countprobe.audit --labels results/labels/labels_human.csv \
    --judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit
python scripts/threshold_sensitivity.py --run results/study \
    --labels results/labels/labels_human.csv --out results/study/threshold_sensitivity.json
python scripts/compare_annotators.py      # human vs AI labels -> results/study/audit/human_vs_ai.json
python -m scripts.make_deck --run results/study --out assets/final_talk.pptx
python -m unittest discover -s tests -p 'test_*.py'
```

`scripts/fill_report.py` copies the analysis figures from `results/study/` to
`docs/figures/` and checks that every figure linked from this report exists. It does not
fill numeric placeholders or modify the report text; the prose and numbers here were
written and checked manually against the versioned artifacts.

Every number in this report comes from the versioned text artifacts listed below, so the
report can be checked without re-running the GPU work:

| Artefact | Written by | Read by |
|---|---|---|
| `results/study/manifest_sd15.jsonl`, `manifest_sdxl.jsonl` | `countprobe.generate` | every analysis |
| `results/study/yolo_counts.jsonl` (and `yolo_sd15.jsonl`, `yolo_sdxl.jsonl`) | `countprobe.judges` | reliability, audit, interventions |
| `results/labels/labels_human.csv` (from `raw_H.csv`) | `scripts.assemble_labels` | `countprobe.audit`, the reliability overlay, threshold sensitivity |
| `results/labels/labels.csv` (earlier AI labels) | `scripts.assemble_labels` | `scripts/compare_annotators.py` only |
| `results/study/audit/human_vs_ai.json` | `scripts/compare_annotators.py` | section 2.3 |
| `results/study/reliability/{reliability.json,reliability_summary.csv,heldout_success.csv,reachability_matched.csv,icc_by_n.csv}` | `countprobe.analyze_reliability` | this report, `scripts.make_deck` |
| `results/study/audit/{audit.json,audit_by_n.csv,response_curve_by_n.csv,audit_by_category.csv}` | `countprobe.audit` | this report, `scripts.make_deck` |
| `results/study/interventions/{interventions.json,interventions_by_arm.csv,decision_rule.md}` | `countprobe.analyze_interventions` | this report, `scripts.make_deck` |
| `results/study/threshold_sensitivity.json` | `scripts.threshold_sensitivity.py` | Appendix A |

Timings on the machine used here, from the manifests: 2,240 SD1.5 images at 512 px and
24 steps, 3.64 s each (136 minutes); 560 SDXL images at 768 px, 11.63 s each
(109 minutes); one YOLO11x pass over 2,800 images on CPU, about 25 minutes; every analysis
under 10 seconds. The 2,800 PNGs and the model weights are not versioned; the manifests,
counts, labels, JSON/CSV artifacts and figures are. The figures in `docs/figures/` are
copies of the ones the analyses write into `results/study/`.

---

## Appendix A. Threshold sensitivity (YOLO confidence 0.15 / 0.25 / 0.5)

The primary threshold is 0.25; 0.15 and 0.5 are sensitivity checks from
`results/study/threshold_sensitivity.json`. The qualitative directions persist at all
three thresholds: response slopes are positive, exact-count accuracy falls with N under
both the detector and the human labels, and reachability is lower at high N. The
magnitudes are threshold-dependent, and the label-detector response-curve difference is
robust at 0.25 and 0.5 but includes zero at 0.15.

**Reliability, reachability and accuracy trend.**

| conf | SD1.5 slope [95% CI] | SDXL slope [95% CI] | SD1.5 reachable | SDXL reachable | judge exact-rate slope [95% CI] | reference exact-rate slope [95% CI] | judge − reference slope diff [95% CI] |
|---|---|---|---|---|---|---|---|
| 0.15 | 1.016 [0.808, 1.248] | 1.418 [1.157, 1.696] | 0.829 [0.724, 0.899] | 0.829 [0.724, 0.899] | −0.0570 [−0.0734, −0.0404] | −0.0615 [−0.0756, −0.0461] | +0.0044 [−0.0083, +0.0179] |
| 0.25 | 0.891 [0.702, 1.103] | 1.282 [1.059, 1.534] | 0.914 [0.825, 0.960] | 0.829 [0.724, 0.899] | −0.0605 [−0.0765, −0.0426] | −0.0615 [−0.0756, −0.0461] | +0.0009 [−0.0129, +0.0163] |
| 0.50 | 0.695 [0.536, 0.868] | 1.067 [0.885, 1.268] | 0.886 [0.790, 0.941] | 0.786 [0.676, 0.866] | −0.0608 [−0.0752, −0.0445] | −0.0615 [−0.0756, −0.0461] | +0.0007 [−0.0135, +0.0155] |

Note that the SD1.5 reliability slope is compatible with 1 at 0.15 and 0.25 but is below
1 at 0.5 (0.695 [0.536, 0.868]); SDXL is above 1 at 0.15 and 0.25, and its 0.5 interval
includes 1 (1.067 [0.885, 1.268]). The "SD1.5 slope is compatible with 1" statement in
the main text therefore applies to the primary threshold 0.25 (and 0.15), not to every
threshold. The reference-label exact-rate slope is identical across rows because the
labels do not depend on the detector threshold; the audit overall agreement and bias do
change with threshold (bias −0.47 at 0.15, −0.86 at 0.25, −1.55 at 0.5).

**Response curve: detector versus human labels on the audited subset.**

| conf | SD1.5 detector slope [95% CI] | SD1.5 label slope [95% CI] | SD1.5 label − detector [95% CI] | SDXL detector slope [95% CI] | SDXL label slope [95% CI] | SDXL label − detector [95% CI] |
|---|---|---|---|---|---|---|
| 0.15 | 1.077 [0.776, 1.423] | 1.242 [0.890, 1.728] | +0.165 [−0.068, +0.434] | 1.364 [1.094, 1.706] | 1.519 [1.159, 2.005] | +0.155 [−0.006, +0.374] |
| 0.25 | 0.927 [0.666, 1.198] | 1.242 [0.890, 1.728] | +0.315 [+0.027, +0.684] | 1.241 [1.002, 1.514] | 1.519 [1.159, 2.005] | +0.278 [+0.061, +0.584] |
| 0.50 | 0.751 [0.517, 0.983] | 1.242 [0.890, 1.728] | +0.491 [+0.144, +0.989] | 1.015 [0.825, 1.218] | 1.519 [1.159, 2.005] | +0.503 [+0.157, +0.962] |

The label-minus-detector slope difference excludes zero at 0.25 and 0.5 for both models
and includes zero at 0.15 for both. The detector understates the response at the primary
threshold and at 0.5; at 0.15 the evidence for a difference is not there.

**Intervention contrasts.** These were tested only on SD1.5 at N = 4 and N = 8, with YOLO
counts only.

| conf | explicit pooled count Δ [95% CI] | cluttered pooled count Δ [95% CI] | cluttered N = 8 count Δ [95% CI] | casual pooled exact Δ [95% CI] | casual pooled count Δ [95% CI] | pooled level(s) meeting joint heuristic |
|---|---|---|---|---|---|---|
| 0.15 | +1.77 [+0.81, +2.89] | −1.50 [−2.78, −0.45] | −2.97 [−5.18, −1.28] | −0.091 [−0.147, −0.034] | +1.23 [+0.42, +2.06] | casual |
| 0.25 | +1.40 [+0.49, +2.42] | −1.37 [−2.47, −0.43] | −2.64 [−4.52, −1.14] | −0.053 [−0.103, +0.000] | +0.82 [+0.07, +1.60] | none |
| 0.50 | +0.93 [+0.26, +1.68] | −1.00 [−1.71, −0.34] | −1.94 [−3.03, −1.00] | −0.025 [−0.075, +0.031] | +0.19 [−0.56, +0.98] | none |

Only casual phrasing at confidence 0.15 meets the post-hoc joint effectiveness heuristic
(both exact-rate and mean-count CIs exclude zero) pooled; its N = 8 cell also meets it at
0.15. At 0.25 and 0.5 no level meets it. The explicit and cluttered count effects persist
across thresholds (pooled count CIs exclude zero at all three), but neither raises exact
rate; all of these contrasts are exploratory, YOLO-only, and untested outside SD1.5 at
N = 4 and N = 8. At every threshold the two reviewed cells keep retry under the 2×
heuristic because the best alternatives remain below twice retry. Whether the best
alternative is cheaper in marginal images per success varies by threshold: it is not at
confidence 0.15 for N = 4 (retry 3.2 images/success against 3.33 for the best
alternative), while it is at 0.25 and 0.5 and at N = 8 for all three thresholds.

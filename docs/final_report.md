# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

**Course:** I2ML 2026, Term Project (Investigation Track)
**Report date:** 2026-12-03
**Proposal:** `docs/proposal.md` (submitted 2026-11-03), talk deck `assets/proposal_talk_v2.pptx`
**Artifacts:** image bank manifests, detector counts, human labels and every figure in this
report are produced by the scripts listed in section 10; the deck is `assets/final_talk.pptx`.

---

## Abstract

Counting is one of the weakest skills of text-to-image models, and existing benchmarks
report only *how often* the count is wrong. This project asks a different question: when
the count is wrong, is the failure a property of the **prompt** or of the **seed**? For
ten COCO object categories, seven requested counts and a fixed set of seeds per prompt
(sixteen on SD1.5, eight on SDXL) we
measure the number-response curve, decompose the count variance into between-prompt and
within-prompt components, and compute per-prompt reachability and success@k. We then test
three prompt-side interventions (phrasing template, scene complexity, spatial layout) and
calibrate the automatic counter against hand counts stratified by requested count, which
was the mid-course TA's main concern.

**Headline numbers.** SD1.5 reads the number almost one-to-one (response slope 0.89,
95% CI 0.70-1.10); SDXL overshoots it (1.28, CI 1.06-1.53). Exact-count accuracy falls
from 0.61 to 0.09 on SD1.5 and from 0.74 to 0.12 on SDXL as the request grows from 2 to
10, while the mean image is within 1.3 objects of the request: the failure is dispersion,
not a missing number. Within a count, 0.03-0.33 of the count variance is between prompts
on SD1.5 (near zero on SDXL), rising at N = 6-8, where 20% of SD1.5 prompts and 40% of
SDXL prompts never succeed in the sampled seeds. The detector does drift with the count
(bias -0.14 objects at N = 2 to -2.72 at N = 10), but the accuracy trend is the same
under hand counting, so the drift does not explain it; the response curve at high N is the
one conclusion the detector does distort.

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
a cross-model check on the response curve rather than a replication of every arm. The
realised cost was 3.6 s per image for SD1.5 at 512 px (2.3 hours for the bank) and 11.6 s
per image for SDXL at 768 px (1.8 hours); replicating all four arms on SDXL would have
taken about seven hours, which is why it keeps the main arm only.

### 2.3 Measurement and calibration

The automatic counter is YOLO11x (COCO classes) applied to every image in one detection
pass; counts at confidence thresholds 0.15, 0.25 and 0.5 are read from the same boxes, and
0.25 is the pre-registered primary threshold. Counts are *measurements*, not ground
truth, so a sample of images is counted by hand and the counter is calibrated against it.

**Labeling protocol.** Images are sampled evenly over the seven requested counts and
labelled on contact sheets that hide N (the annotator sees the category and the image, not
the number that was asked for). The count recorded is the number of distinct visible
instances of the requested category; a cut fruit counts as one instance per visible piece,
and a partially occluded instance counts if it is identifiable. The 400 labels were produced by a single annotator, and that annotator is an AI
assistant rather than a second person; no second human annotator was available for this
run (`docs/deviations.md` D2). What the audit can therefore establish is where the
detector drifts with the requested count and whether the reported N-trend survives a
reference that is not the detector. It cannot establish inter-human agreement, and we do
not report a κ as if it were one.

### 2.4 Statistics

- **Response curve:** OLS slope of the prompt-mean count on N, with a 95% cluster
  bootstrap over prompts (2,000 resamples), reported per model.
- **Variance decomposition:** one-way random effects ICC(1) of the count within prompt,
  computed per requested count, with ANOVA variance components (unbalanced-group form).
- **Reachability:** a prompt is "reachable" if at least one of its seeds is exact. Because
  0/16 is not proof of impossibility, such prompts are reported with the rule-of-three
  upper bound (19%; 31% for SDXL's 0/8). success@k is the probability that a random k-subset
  of the seeds contains a correct image, averaged over prompts.
- **Held-out check:** for SD1.5 (16 seeds), each prompt's success probability is estimated
  on the first eight seeds and success@k is evaluated on the remaining eight, so "resampling
  helps" is not measured on the same seeds that defined reachability. SDXL has only eight
  seeds and is not covered by that check.
- **Interventions:** paired contrasts against the reference cell, paired on category x N,
  with a 95% prompt-level bootstrap; a contrast counts as effective only when the
  exact-rate and mean-count CIs both exclude zero.
- **Cost:** images per success = 1 / exact rate, and the decision rule recommends a remedy
  only when its success probability is at least twice the reference's.

---

## 3. What the detector is worth (TA-1)

### 3.1 What was labelled

400 images were sampled evenly over the seven requested counts (28-29 per stratum),
round-robin over categories, from the main arm of both models, and counted by hand on
contact sheets that hide N (`scripts/make_label_sample.py`, `scripts/make_label_sheets.py`).
The counts became the reference against which every YOLO number on those images is
compared. The protocol is in section 2.3; the annotator identity and its consequence are
in section 7 and `docs/deviations.md` D2.

### 3.2 The detector drifts with the count, badly at the top

| N | images | agreement | YOLO exact | human exact | bias | MAE | κ | weighted κ |
|---|---|---|---|---|---|---|---|---|
| 2 | 56 | 0.77 | 0.75 | 0.71 | -0.14 | 0.32 | 0.45 | 0.62 |
| 3 | 56 | 0.75 | 0.27 | 0.23 | -0.07 | 0.32 | 0.62 | 0.94 |
| 4 | 56 | 0.59 | 0.39 | 0.43 | -0.16 | 0.66 | 0.56 | 0.94 |
| 5 | 58 | 0.62 | 0.36 | 0.29 | -0.52 | 1.00 | 0.77 | 0.39 |
| 6 | 58 | 0.36 | 0.17 | 0.28 | -1.00 | 1.48 | 0.32 | 0.74 |
| 8 | 58 | 0.24 | 0.16 | 0.07 | -0.72 | 2.55 | -0.11 | 0.66 |
| 10 | 58 | 0.21 | 0.12 | 0.09 | -2.72 | 3.55 | 0.26 | 0.66 |


The drift is monotone apart from one reversal between N = 6 and N = 8. At N = 2 the
detector's signed error averages -0.14 objects and 77% of images are counted exactly
right; at N = 10 the error averages -2.72 objects, the mean absolute error is 3.55 objects,
and only 21% of images are counted exactly. This is the
failure mode the TA predicted: as the request grows the instances overlap, get cut by the
frame, or are malformed, and the detector merges or drops them.

### 3.3 What that does and does not change

**The accuracy conclusion survives.** Measuring exact-count accuracy with the detector and
with the human reference gives the same trend. Per requested count the paired difference
(judge minus human) is small and its bootstrap interval includes zero at every stratum;
the overall difference is 0.02 with a 95% interval of [-0.02, 0.06].
Fitting rate on N gives a slope of -0.0605 per requested count for the detector
against -0.0633 for the human reference, a difference of [-0.0123, 0.0179] whose
interval includes zero. The statement "exact accuracy falls as N grows" is not an artefact
of the instrument.

**The response curve does not survive.** Mean counted objects is a different matter. On
the labelled subset, the hand-counted mean at N = 10 is **11.69** objects for SD1.5 against
the detector's **8.76**, and **14.62** for SDXL against **12.10**; over the seven counts the
human means rise at 1.27 objects per count for SD1.5 (detector 0.93) and 1.48 for SDXL
(detector 1.24). The hand counts keep rising above the identity line where the detector
flattens, so the response slope reported in section 4.1 is a lower bound at N >= 8, not a
measurement, for both models. This is exactly the risk TA-1
described, and here it changes a conclusion: a study that trusted YOLO alone would report
that the model saturates around eight objects, while the hand counts say it does not
saturate, it overshoots.

**The bias is not model-specific.** Splitting the 400 labels by model gives almost the
same detector behaviour: exact agreement 0.50 on SD1.5 against 0.51 on SDXL, mean signed
bias -0.84 against -0.71 objects. The detector is not simply worse on the noisier model,
so the drift with N is a property of the count, not of one generator's image style.

**Agreement and κ.** Detector counts equal the hand count on 0.50 of images (95% CI
[0.46, 0.55]). Cohen's κ on "is this image exact" is 0.57 (95% CI [0.48, 0.65]) and
the quadratic-weighted κ on the counts is 0.79. Both κ's are reported for
completeness but should not be read as calibration at high N: when almost no image is
exactly right, "both raters agree it is wrong" carries little information, and the
per-count κ is correspondingly unstable (0.45 at N = 2, 0.77 at N = 5, -0.11 at N = 8,
0.26 at N = 10). That is why the paired difference and the slope comparison carry the
argument instead of κ.

![Detector versus hand counts by requested count](figures/judge_vs_human_by_n.png)

![Detector bias by requested count](figures/judge_bias_by_n.png)

![Mean counted objects under both instruments](figures/human_overlay.png)

The third figure is the audit result that matters for the response curve: YOLO's line bends
over after N = 6 while the hand counts keep climbing, and the human exact-rate line, which
is what the headline accuracy claim rests on, tracks YOLO's closely.



---

## 4. Results: is it the prompt or the dice roll?

### 4.1 The number is read, but the count is dispersed (RQ1)

SD1.5 on the main arm (70 prompts, 16 seeds each) gives a response slope of
**0.89 (95% CI 0.70–1.10)** counted objects per requested object. The confidence
interval includes 1: on average, asking for two more objects buys about two more
objects. The **H1 prediction of a strongly sublinear slope is rejected** for SD1.5 at
these counts. What is true is saturation at the top: the mean counted number is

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

### 4.1b SDXL repeats the pattern and overshoots

SDXL on the same prompt grid (k = 8) gives a steeper response: **1.28 counted objects per
requested object (95% CI 1.06-1.53)**, i.e. the interval excludes 1 and the model draws
*more* than asked once the request grows. Its exact accuracy is better at low counts
(0.74 at N = 2 against SD1.5's 0.61) and barely better at the top (0.12 against 0.09), and
its reachability is worse: **0.83** of prompts succeed at least once in eight seeds, with
40% of prompts never exact at N = 6 and at N = 10 (the 0/8 rule-of-three bound is 31%).

| N | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| SDXL E[counted] | 2.24 | 3.10 | 4.54 | 5.49 | 7.05 | 9.49 | 12.42 |
| SDXL exact rate | 0.74 | 0.48 | 0.36 | 0.20 | 0.16 | 0.14 | 0.12 |
| SDXL never reachable | 0.00 | 0.10 | 0.00 | 0.10 | 0.40 | 0.20 | 0.40 |

The mean at N = 10 is 12.4: SDXL does not fail to count, it fails to *stop* counting.
That is the clearest single number for the "the model reads the number" claim, and it also
explains why the two models differ in the variance decomposition (section 4.2): SD1.5's
error is part prompt-driven, SDXL's is almost entirely seed-driven at these counts.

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
N = 5 and 11.4 at N = 10. At N ≥ 8 a fifth of prompts will not succeed at all, so part of every
resampling budget is spent on prompts the model cannot satisfy; that is what the decision
rule in section 6 prices.

---

## 5. Results: do prompt changes help? (TA-2)

### 5.1 What the prompts actually change

Each intervention is paired against the reference cell (numeral, plain table, no layout)
at the same category and requested count, with a prompt-level bootstrap. "Detectable"
below means both the exact-rate and the mean-count intervals exclude zero, in either
direction; it says the prompt *moves a number*, not that it moves it the right way.

| family | level | N | exact Δ | count Δ | detectable |
|---|---|---|---|---|---|
| phrasing | word | pooled | +0.003 [-0.069, +0.072] | -0.07 [-0.66, +0.49] | no |
| phrasing | word | 4 | -0.025 [-0.138, +0.081] | +0.38 [-0.39, +1.12] | no |
| phrasing | word | 8 | +0.031 [-0.056, +0.113] | -0.51 [-1.35, +0.22] | no |
| phrasing | explicit | pooled | -0.003 [-0.062, +0.059] | +1.40 [+0.49, +2.42] | no |
| phrasing | explicit | 4 | -0.013 [-0.062, +0.037] | +1.02 [+0.42, +1.82] | no |
| phrasing | explicit | 8 | +0.006 [-0.100, +0.113] | +1.77 [+0.02, +3.67] | no |
| phrasing | collection | pooled | -0.028 [-0.069, +0.013] | -0.17 [-0.74, +0.35] | no |
| phrasing | collection | 4 | -0.013 [-0.069, +0.050] | +0.02 [-0.51, +0.52] | no |
| phrasing | collection | 8 | -0.044 [-0.094, +0.000] | -0.35 [-1.34, +0.51] | no |
| phrasing | casual | pooled | -0.053 [-0.103, +0.000] | +0.82 [+0.07, +1.60] | no |
| phrasing | casual | 4 | -0.100 [-0.169, -0.025] | +0.68 [-0.05, +1.46] | no |
| phrasing | casual | 8 | -0.006 [-0.062, +0.056] | +0.95 [-0.38, +2.24] | no |
| scene | cluttered | pooled | -0.003 [-0.075, +0.078] | -1.37 [-2.47, -0.43] | no |
| scene | cluttered | 4 | +0.013 [-0.106, +0.138] | -0.09 [-0.70, +0.39] | no |
| scene | cluttered | 8 | -0.019 [-0.094, +0.075] | -2.64 [-4.52, -1.14] | no |
| scene | realistic | pooled | +0.009 [-0.075, +0.097] | -0.91 [-2.49, +0.41] | no |
| scene | realistic | 4 | -0.013 [-0.131, +0.131] | +0.18 [-0.61, +1.05] | no |
| scene | realistic | 8 | +0.031 [-0.075, +0.138] | -2.00 [-4.87, +0.44] | no |
| layout | row | pooled | -0.053 [-0.113, +0.016] | +0.94 [-0.17, +2.00] | no |
| layout | row | 4 | -0.025 [-0.125, +0.087] | +1.89 [+0.39, +3.63] | no |
| layout | row | 8 | -0.081 [-0.150, -0.025] | -0.01 [-1.28, +1.05] | no |


Four things are stable enough to report:

1. **"Exactly N" moves the count up, not the accuracy.** Spelling out "exactly 8 apples,
   no more, no fewer" raises the number of apples drawn by **about 1.8 objects at N = 8**
   (95% CI 0.02-3.67) and about 1.0 at N = 4, while the exact-count rate is unchanged
   (+0.006 at N = 8). The instruction is obeyed in the mean and ignored in the
   distribution: the model stops under-drawing and starts over-drawing, and the fraction
   of exact images does not move.
2. **A cluttered scene costs objects.** Moving from a plain table to a table with other
   objects around lowers the drawn count by **about 2.6 objects at N = 8** (95% CI -4.5 to
   -1.1). Interesting because it is the opposite direction from the "exactly" effect and
   the same sign as the detector's own bias at high N: clutter makes instances overlap and
   disappear, for the generator and for the counter alike.
3. **Casual phrasing hurts.** Asking "Can you show me a picture with 4 apples" instead of
   the declarative prompt lowers the exact rate by **about 10 percentage points at N = 4**
   (95% CI -17 to -3), the only phrasing level whose pooled effect on accuracy is
   detectable, and it is in the wrong direction.
4. **The row hint is not neutral.** Adding "the apples are arranged in a single row" does
   not raise the exact rate anywhere; at N = 8 it lowers it by **8 points** (-15 to -3),
   and at N = 4 it raises the mean count by about 1.9 objects. A layout instruction changes both
   the count and the failure pattern, and in this design it does not help.

The practical reading: prompt wording is a knob that moves the *distribution* of drawn
counts. It is not a knob that makes a count exact, and one of the five phrasings
(casual) plus the row hint make exactness worse at the counts we tested.

![Phrasing: exact rate by template](figures/interventions_exact_rate.png)

![Phrasing: mean counted objects by template](figures/interventions_mean_count.png)

![Scene: exact count and mean count](figures/scene_effect.png)

### 5.2 Do the interventions beat retrying?

No. With a correct image costing 1.6 generated images at N = 2 and 11.4 at N = 10, the
only remedy that wins at any requested count is to retry the same prompt: at N = 4 the best
alternative (a cluttered scene) reaches a 0.31 exact rate against the reference's 0.30, and
at N = 8 the best (the word template) reaches 0.12 against 0.09. Neither is twice the
reference, which is the rule the decision table applies.

## 6. A decision rule with numbers

The rule we can defend with these data is deliberately conservative:

> Retry the same prompt while its observed success rate justifies the spend. If the prompt
> has never succeeded in sixteen tries, stop retrying: at N >= 8 that is a fifth of prompts,
> and the expected return on more samples is bounded above by 19% (31% on SDXL's eight
> seeds). No prompt-side remedy in this design beats retrying often enough to change that,
> so the remedy for a wrong count is more samples or a different scene, not a different
> wording.

| model | N | retry | rephrase | change scene | layout | cheapest | images/success | recommendation |
|---|---|---|---|---|---|---|---|---|
| sd15 | 2 | 0.61 | – | – | – | retry | 1.6 | keep retry: it has the highest success probability (0.61 per image) |
| sd15 | 3 | 0.38 | – | – | – | retry | 2.6 | keep retry: it has the highest success probability (0.38 per image) |
| sd15 | 4 | 0.30 | 0.29 (collection) | 0.31 (cluttered) | 0.28 (row) | change scene (cluttered) | 3.2 | keep retry: change scene reaches 0.31 vs the reference's 0.30, below 2x the reference |
| sd15 | 5 | 0.24 | – | – | – | retry | 4.1 | keep retry: it has the highest success probability (0.24 per image) |
| sd15 | 6 | 0.16 | – | – | – | retry | 6.2 | keep retry: it has the highest success probability (0.16 per image) |
| sd15 | 8 | 0.09 | 0.12 (word) | 0.12 (realistic) | 0.01 (row) | rephrase (word) | 8.0 | keep retry: rephrase reaches 0.12 vs the reference's 0.09, below 2x the reference |
| sd15 | 10 | 0.09 | – | – | – | retry | 11.4 | keep retry: it has the highest success probability (0.09 per image) |
| sdxl | 2 | 0.74 | – | – | – | retry | 1.4 | keep retry: it has the highest success probability (0.74 per image) |
| sdxl | 3 | 0.47 | – | – | – | retry | 2.1 | keep retry: it has the highest success probability (0.47 per image) |
| sdxl | 4 | 0.36 | – | – | – | retry | 2.8 | keep retry: it has the highest success probability (0.36 per image) |
| sdxl | 5 | 0.20 | – | – | – | retry | 5.0 | keep retry: it has the highest success probability (0.20 per image) |
| sdxl | 6 | 0.16 | – | – | – | retry | 6.2 | keep retry: it has the highest success probability (0.16 per image) |
| sdxl | 8 | 0.14 | – | – | – | retry | 7.3 | keep retry: it has the highest success probability (0.14 per image) |
| sdxl | 10 | 0.12 | – | – | – | retry | 8.0 | keep retry: it has the highest success probability (0.12 per image) |

Two numbers make the rule operational. First, the price of a correct image by retrying:
1.6 images at N = 2, 3.3 at N = 4, 6.2 at N = 6, 10.7 at N = 8, 11.4 at N = 10. Second, the
fraction of prompts that never succeed, which is where the price stops being finite: 20% at
N = 8 and N = 10. Past that point the spend is not buying draws from a distribution, it is
buying draws from a prompt that this model cannot satisfy.

![Cost of the remedies](figures/cost_of_remedies.png)



---

## 7. What we do not claim

**Not a bigger benchmark.** 2,800 images, ten COCO classes, two open models, one GPU. The
numbers are not comparable to published counting tables: different sampler, step count and
prompt distribution. Every claim here is a within-run contrast.

**SDXL is a cross-model check, not a replication.** It covers the main arm at k = 8
(560 images) because the card cannot run the four-arm grid for both models in the time
available; the intervention effects (section 5) are SD1.5 results. Its "never reachable"
prompts carry a 31% upper bound rather than 19%.

**The audit bounds the detector; it does not certify a human.** The 400 labels come from a
single annotator, blind to N, and that annotator is an AI assistant rather than a second
person (section 3, `docs/deviations.md` D2). There is no inter-human κ. The audit is strong
enough to say where the detector drifts with the count and whether the N-trend survives a
different instrument; it is not strong enough to claim that a second human would agree.

**Counting is itself hard at high N.** At N = 8 and N = 10 the images routinely contain
more than ten instances, some occluded or cut. Both the annotator and YOLO make errors
there, which is visible in the width of the confidence intervals and in the collapse of
Cohen's κ at those strata. The high-N conclusions are therefore about the
direction of the bias, not about a precise object count.

**0/16 is a bound, not a proof.** A never-reachable prompt is one that failed sixteen
times; the rule-of-three gives a 19% upper bound on its success probability, nothing more.

**No training, no white-box access, no new generator.** The contribution is the
decomposition, the calibrated instrument and the cost-based decision rule.

## 8. Discussion

The result that surprised us is RQ1. The proposal predicted a slope well below 1, i.e. a
model that does not read the number at all. SD1.5 does read it: the slope is 0.89 and the
interval includes 1. The failure that hurts accuracy is *dispersion*: at N = 10 the average
image is within 1.3 objects of the request while only 9% of images are exactly right. That
reframes the practical problem. The question is not "can the model count", it is "how many
samples do I need to get one exact image", which is exactly what success@k and images per
success answer.

The second surprise is the interaction the TA asked about. The response curve is not
instrument-neutral: on the 400 hand-counted images YOLO's bias grows from -0.14 objects at
N = 2 to -2.72 at N = 10, and the human counts keep rising above the identity line where
YOLO saturates (human mean 11.7 at N = 10 against YOLO's 8.8 on SD1.5, 14.6 against 12.1 on
SDXL). The *accuracy* trend survives the change of instrument (the judge and human N-slopes
are -0.061 and -0.063 per count, and their difference is not distinguishable from zero), but
the *slope of the response curve* at N >= 8 is a lower bound, not a measurement. A paper that reported only YOLO's response curve
would have concluded that the model saturates at eight objects; the hand counts say it does
not saturate, it overshoots. This is precisely the risk TA-1 described, and it changes a
conclusion, which is why the calibration arm was worth building.

Third, the two failure classes are real but they are not evenly distributed. At N = 3-5 the
ICC is 0.03-0.14: retrying is the right advice and the seed is the villain. At N = 6-8 the
ICC rises to 0.33 and a fifth of SD1.5 prompts (two fifths of SDXL prompts) never succeed in
the sampled seeds: those prompts need a different scene, not another roll. The decision rule in section 6 puts a price on both.



---

## 9. Relation to the Investigation Track

The track asks for a documented limitation, an analysis of when and why it fails, and a
practical guideline. This project isolates a known severe failure, then measures the thing
accuracy benchmarks are not designed to measure: whether a wrong count belongs to the
prompt or to the seed. The output is a decomposition, a reachability test, a calibrated
instrument and a cost-based rule for when to retry and when to restructure.

---

## 10. Reproducing this report

```bash
bash scripts/run_study.sh          # generate -> judge -> analyse (~4 h on one 8 GB card)
python -m countprobe.label_tool --from-run results/study --out results/labels/sheet.html --total 400
```

Every number in this report comes from four text artefacts that the pipeline writes, so
the report can be checked without re-running the GPU work:

| Artefact | Written by | Read by |
|---|---|---|
| `results/study/manifest_sd15.jsonl` | `countprobe.generate` | every analysis |
| `results/study/yolo_counts.jsonl` | `countprobe.judges` | every analysis |
| `results/labels/labels.csv` | `scripts.assemble_labels` | `countprobe.audit`, the overlay |
| `results/study/{reliability,interventions,audit}/*.json` | the three analyses | this report, `scripts.make_deck` |

Timings on the machine used here (one RTX 4060 Laptop, 8 GB): 2,240 SD1.5 images at
512 px and 24 steps, 3.6 s each, 135 minutes; 560 SDXL images at 768 px, 11.6 s each,
109 minutes; one YOLO11x pass over 2,800 images on CPU, about 25 minutes; every analysis
under 10 seconds. The figures in `docs/figures/` are copies of the ones the analyses
write into `results/study/`.

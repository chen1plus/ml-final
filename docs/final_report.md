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

### 3.1 What was labelled

400 images were sampled evenly over the seven requested counts (28-29 per stratum),
round-robin over categories, from the main arm of both models, and counted by hand on
contact sheets that hide N (`scripts/make_label_sample.py`, `scripts/make_label_sheets.py`).
The counts became the reference against which every YOLO number on those images is
compared. The protocol is in section 2.3; the annotator identity and its consequence are
in section 7 and `docs/deviations.md` D2.

### 3.2 The detector drifts with the count, badly at the top

{{AUDIT_TABLE}}

The pattern is monotone. At N = 2 the detector's signed error averages -0.04 objects and
71% of images are counted exactly right; at N = 10 the error averages -2.93 objects, the
mean absolute error is 3.8 objects, and only 17% of images are counted exactly. This is
the failure mode the TA predicted: as the request grows the instances overlap, get cut by
the frame, or are malformed, and the detector merges or drops them.

### 3.3 What that does and does not change

**The accuracy conclusion survives.** Measuring exact-count accuracy with the detector and
with the human reference gives the same trend. Per requested count the paired difference
(judge minus human) is small and its bootstrap interval includes zero at every stratum;
the overall difference is {{PAIRED_DIFF}} with a 95% interval of {{PAIRED_DIFF_CI}}.
Fitting rate on N gives a slope of {{SLOPE_JUDGE}} per requested count for the detector
against {{SLOPE_HUMAN}} for the human reference, a difference of {{SLOPE_DIFF}} whose
interval includes zero. The statement "exact accuracy falls as N grows" is not an artefact
of the instrument.

**The response curve does not survive.** Mean counted objects is a different matter. On
the labelled subset the human mean at N = 10 is {{HUMAN_MEAN_10}} against the detector's
{{JUDGE_MEAN_10}}, and the slope of the human mean on N over the labelled counts is
{{HUMAN_SLOPE}} against {{JUDGE_SLOPE}} for the detector. The hand counts keep rising
above the identity line where the detector flattens, so the response slope reported in
section 4.1 is a lower bound at N >= 8, not a measurement. This is exactly the risk TA-1
described, and here it changes a conclusion: a study that trusted YOLO alone would report
that the model saturates around eight objects, while the hand counts say it does not
saturate, it overshoots.

**Agreement and κ.** Detector counts equal the hand count on {{AGREE}} of images (95% CI
{{AGREE_CI}}). Cohen's κ on "is this image exact" is {{KAPPA}} (95% CI {{KAPPA_CI}}) and
the quadratic-weighted κ on the counts is {{WKAPPA}}. Both κ's are reported for
completeness but should not be read as calibration at high N: when almost no image is
exactly right, "both raters agree it is wrong" carries little information, which is why
per-count κ turns degenerate at N = 8 and 10 and why the paired difference and the slope
comparison carry the argument instead.

![Detector versus hand counts by requested count](figures/judge_vs_human_by_n.png)

![Detector bias by requested count](figures/agreement_by_n.png)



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
there, which is visible in the width of the confidence intervals and in the drop of
quadratic-weighted κ at those strata. The high-N conclusions are therefore about the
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
instrument-neutral: on the 200 hand-counted images YOLO's bias grows from -0.04 objects at
N = 2 to -2.93 at N = 10, and the human counts keep rising above the identity line where
YOLO saturates (human mean 11.7 at N = 10 against YOLO's 8.8). The *accuracy* trend survives
the change of instrument (the judge and human N-slopes are -0.064 and -0.062 per count, and
their difference is not distinguishable from zero), but the *slope of the response curve* at
N >= 8 is a lower bound, not a measurement. A paper that reported only YOLO's response curve
would have concluded that the model saturates at eight objects; the hand counts say it does
not saturate, it overshoots. This is precisely the risk TA-1 described, and it changes a
conclusion, which is why the calibration arm was worth building.

Third, the two failure classes are real but they are not evenly distributed. At N = 3-5 the
ICC is 0.03-0.14: retrying is the right advice and the seed is the villain. At N = 6-8 the
ICC rises to 0.33 and a fifth of prompts never succeed in sixteen seeds: those prompts need
a different scene, not another roll. The decision rule in section 6 puts a price on both.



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
512 px and 24 steps, 3.6 s each, 135 minutes; 560 SDXL images at 768 px, 8.2 s each,
77 minutes; one YOLO11x pass over 2,800 images on CPU, about 25 minutes; every analysis
under 10 seconds. The figures in `docs/figures/` are copies of the ones the analyses
write into `results/study/`.

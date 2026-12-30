# Deviations from the proposal, and why

The proposal (`docs/process/proposal.md`) is kept unchanged as the record of what we promised.
This file records every place where the finished project departs from it, so that the
report's numbers can be read against the right expectations. Each entry says what was
planned, what was done, and whether it weakens a claim.

**Last updated:** 2026-12-15. This revision reflects the corrected final analyses and
the fixes made in the final review (see D6 for the change log).

## D1. SDXL coverage is the main arm only, at k = 8

**Planned:** two models (SD1.5 and SDXL), all conditions, 16 seeds on the main grid,
~3,500 images in total.

**Done:** SD1.5 covers all four arms (2,240 images, k = 16 on the main arm); SDXL covers
the main arm only, at k = 8 (560 images). 2,800 images in total.

**Why:** the study ran on one RTX 4060 Laptop with 8 GB of VRAM. Realized generation
cost was 3.6 s per image for SD1.5 at 512 px (2.3 h for its 2,240 images) and 11.6 s per
image for SDXL at 768 px (1.81 h for its 560 images). Running the full 2,240-image
four-arm grid on SDXL would have cost about 7 h of generation, so SDXL keeps the main arm.
The main arm is where RQ1-RQ3 live.

**What it costs:** the intervention results (RQ4) are measured on SD1.5 (all three arms) and
FLUX.1-schnell (phrasing only) but never on SDXL, and only at N = 4 and N = 8 (D8), so
their generality across models and counts is limited. A 0/8
prompt on SDXL has an exact one-sided 95% Clopper-Pearson upper bound of 31.2% on its
per-seed success probability, against 17.1% for a 0/16 SD1.5 prompt; both are reported
with that bound. At a matched budget of k = 8 both models have the same reachability
estimate, 0.829 [0.724, 0.899] (SD1.5's first 8 seeds; SDXL's only 8), and SD1.5's average
over all 8-seed subsets is 0.783 [0.712, 0.848], so SDXL is not worse at equal budget.
The held-out success check exists only for SD1.5 (D9). The cross-model comparison is
therefore about the response curve and the variance split, not about the interventions.

## D2. Two human counts per image, no adjudication (plus an earlier AI label set kept for comparison)

**Planned:** 400 images labelled by two human annotators, 200 per model, Cohen's kappa between
them, adjudication of disagreements; exact count plus instance-level error types
(omission, merge, occlusion, duplicate/reflection, category substitution); all headline
results reported under both the detector and the human labels, with human labels winning
disagreements. Proposal success criterion: at least 400 human labels with kappa >= 0.6 and
documented adjudication.

**Done:** the 400 sampled images (D3) were counted by **two human annotators**, each
independently and blind to the requested count, on blind contact sheets that show only an image id and the
category (`scripts/make_blind_sheets.py`; the sample order is shuffled, so N cannot be
read from position). The first annotator's raw counts are `results/labels/raw_H.csv`; the assembled reference
file is `results/labels/labels_human.csv` (annotator `H`), and every audit number, the
reliability overlay and the threshold-sensitivity audit block use it. Two counts entered
as 3.5 (image ids 159 and 259) were recorded as 4. The ten images with the largest
human/AI/detector disagreement were re-checked by the first annotator and kept; several are
blurry or merged renders where any count is uncertain.

An earlier label set on the same 400 images, produced by a single **AI annotator** (an AI
assistant) blind to N, is kept in `results/labels/labels.csv` (annotator `A`, raw files
`raw_A.csv`/`raw_B.csv`) for comparison only. `scripts/compare_annotators.py` writes
`results/study/audit/human_vs_ai.json`: human vs AI exact agreement 0.573, within one
object 0.820, mean absolute difference 0.96, quadratic-weighted kappa 0.924, mean
AI-minus-human -0.09 objects; exact agreement falls from 0.86 at N = 2 to 0.34 at N = 10.
This is **human-vs-AI agreement, not inter-human agreement**.

**Second annotator:** the second annotator counted the same 400 images and the 100
FLUX.1-schnell images independently, on the same blind sheets (image id and category
only) and rules. Raw counts are
`results/labels/raw_H2_sd.csv` and `raw_H2_flux.csv` (annotator `H2`), assembled into
`labels_human2.csv` and `labels_flux2.csv`, so every audit image has two human counts.
`scripts/inter_annotator.py` writes `results/study/audit/inter_annotator.json`: over the
500 images exact agreement 0.876, within one 0.936, quadratic-weighted kappa 0.949,
unweighted Cohen's kappa 0.862 (SD 400 images: exact 0.855, quadratic kappa 0.948; FLUX 100
images: exact 0.960, quadratic kappa 0.954). Disagreement concentrates at large counts: on
the SD images exact agreement is 0.90-0.96 for N <= 5 but 0.72 at N = 10, where the second
annotator counts 1.29 more on average. Nine images differ by 5 or more.

There is **no adjudication**: the first count (`H`) stays the reference for every audit
number, and `H2` is used only for inter-annotator agreement. The kappa reported by
`countprobe/audit.py` is detector-reference agreement, not inter-human agreement. The
proposal's success criterion is therefore **mostly met**: 400 human labels with two
independent counts and kappa >= 0.6 exist, but there is no documented adjudication. No
instance-level error types were annotated, and labels were collected for the main arm
only, so no all-headline label replication was done.

**Why:** the two counts differ little (quadratic kappa 0.95), so the first annotator's
counts were kept as the reference without a separate adjudication step; the AI pass had been
run first, before the human labels existed, and is kept because comparing it with the
human counts is informative about AI annotation, not because it is a second rater.

**What it costs:** the audit can show *where* the detector drifts with the count, whether
the exact-accuracy N-trend survives a human reference, and that the response curve is
detector-dependent, and the second count shows the human reference itself is reliable
(kappa 0.95), though less so for large piles. The audit results
barely move between the two label sets (detector-reference agreement 0.50 with the AI
labels, 0.56 with the human labels; N = 10 reference means 11.69/14.62 with the AI labels,
11.66/14.69 with the human labels), so no conclusion depends on which one is used.
Because the labels are main-arm only, they cannot validate RQ4, ICC or reachability.

## D3. Audit sample composition

**Planned:** 400 images (200 per model), stratified over N and over judge-human
disagreement, labelled by two annotators with exact count plus instance-level error type.

**Done:** the committed sample is 200 SD1.5 + 200 SDXL (400 total), **main arm only**
(numeral phrasing, plain scene, no layout), 28-29 images per requested count N **per
model** (56-58 pooled per N). Within each N stratum, `scripts/make_label_sample.py`
round-robins over the ten categories and picks the deterministic lowest 2-3 seeds per
prompt (category x N), then shuffles the order with seed 0; `scripts/make_label_sheets.py` and
`scripts/make_blind_sheets.py` build blind contact sheets that show only the image,
category and image id (the human labels used the latter). The sample is
**not proportional** to the bank (SD1.5 has 2,240 images and SDXL 560; their main arms
have 1,120 and 560), **not correctness-enriched**, and **not the whole bank**. The human
raw file `raw_H.csv` is assembled against `sample.csv`; the AI raw files `raw_A.csv`
(SD1.5) and `raw_B.csv` (SDXL) are assembled against the paired `sample_sd15.csv` and
`sample_sdxl.csv` by `scripts/assemble_labels.py`.

`countprobe.label_tool --from-run` implements a different main-arm sampler: it splits the
total evenly across models and counts and prefers a half-and-half mix of YOLO-correct and
YOLO-wrong images in each model x N cell, writing an explicit `--sample-out` mapping.
That sampler was **not** used to produce the committed labels; for the committed files
`label_tool --sample` is only a read-only blind-sheet renderer. The README commands
therefore distinguish rebuilding the committed `labels.csv` from building a new sample.

**Why:** the TA asked for the detector's accuracy stratified by requested count. Restricting
to the main arm keeps N clean (no intervention arms at N = 4 and N = 8), and deterministic
lowest seeds make the sample reproducible without using detector correctness. Equal
200/200 allocation gives both models the same label budget.

**What it costs:** the committed sample is a deterministic main-arm subsample, not a
probability sample of the bank, so labelled per-N exact rates are not bank-wide rates; the
audit reports labelled and unlabelled rates side by side. The sample cannot speak to
phrasing, scene or layout arms, and an alternative `label_tool --from-run` sample would be
correctness-balanced and therefore not comparable to the committed labels.

## D4. Generation settings and reproducibility

**Planned:** 512 px / 24 steps for SD1.5, 768 px for SDXL, no further specification.

**Done:** both models at 24 steps, guidance 7.0, fp16, the stock scheduler of each
pipeline, deterministic per-prompt seeds derived from the prompt id (CRC32), one image
per (prompt, seed). `requirements.txt` now pins the direct dependency versions used for
the final study and analyses. Model revisions are **not** pinned, image hashes are not
recorded, and the exact CUDA/cuDNN/GPU state was not captured at generation time.
Deterministic seeds reproduce the same prompt-to-seed schedule, **not pixel-identical
images** across model revisions, library versions or hardware; pixel-level reproducibility
would require pinned model revisions, image hashes and a captured environment.

**Why:** a deterministic seed schedule is enough for paired internal comparisons, and
pinning the direct requirements was added in the final review so the analysis environment
is at least recorded.

**What it costs:** every claim is a within-run contrast; absolute accuracies are not
comparable to a paper that used a different sampler, step count, prompt set or library
version. The weights and images are not versioned (the 2,800 PNGs are omitted from git;
`.cache/` holds weights), so exact regeneration is a close match, not a bitwise guarantee.

## D5. Thresholds, audit design and threshold sensitivity

**Planned:** YOLO11-x at two confidence thresholds (not named), with all headline results
under both; calibration labels from two annotators; all headline results under both the
detector and the human labels, with human labels winning disagreements.

**Done:** one detection pass stores counts at 0.15, 0.25 and 0.5; **0.25 is the primary
threshold** for every reported analysis. The proposal named neither threshold, so 0.25 was
chosen for the reported analyses but was **not pre-registered**. After the
final review, `scripts/threshold_sensitivity.py` was actually run at all three thresholds
and writes `results/study/threshold_sensitivity.json`; it covers reliability slopes,
audit accuracy and response-curve slopes, every intervention contrast and the decision
rows. The 400-image audit uses one detector and the human reference labels (D2) on the
main-arm subset, not all headlines under two judges.

- **Conf 0.15:** reliability slopes 1.016 [0.808, 1.248] (SD1.5) and 1.418 [1.157, 1.696]
  (SDXL); audit judge-minus-reference accuracy slope difference +0.0044 [-0.0083, 0.0179]
  (includes 0); response-curve label-minus-detector difference +0.165 [-0.068, 0.434]
  (SD1.5) and +0.155 [-0.006, 0.374] (SDXL), both including 0; casual phrasing meets the
  joint effectiveness heuristic at this threshold only.
- **Conf 0.25 (primary):** reliability slopes 0.89 [0.70, 1.10] and 1.28 [1.06, 1.53];
  audit accuracy slope difference +0.0009 [-0.0129, 0.0163] (includes 0); response-curve
  label-minus-detector difference +0.315 [0.027, 0.684] (SD1.5) and +0.278 [0.061, 0.584]
  (SDXL); no pooled level or per-N cell meets the joint intervention heuristic.
- **Conf 0.5:** reliability slopes 0.695 and 1.067; audit accuracy slope difference +0.0007
  [-0.0135, 0.0155] (includes 0); response-curve difference +0.491 [0.144, 0.989] (SD1.5)
  and +0.503 [0.157, 0.962] (SDXL); no intervention meets the heuristic.

**Why:** a single threshold would leave the detector's arbitrary cutoff unexamined. The
proposal promised two thresholds without naming them; three are stored from one pass, and
the sensitivity run now bounds the choice.

**What it costs:** reliability and audit-accuracy conclusions keep their direction at all
three thresholds. The response-curve distortion (reference-label slopes steeper than
detector slopes) is robust at 0.25 and 0.5 but **not at 0.15**, where the paired
label-minus-detector interval includes 0. Intervention effectiveness is not robust:
casual phrasing meets the joint rule at 0.15 but not at 0.25 or 0.5. Causal
wording should reflect that 0.25 is the primary threshold chosen for this analysis; it
must not be called pre-registered. A single detector is still used, and the
audit labels come from a single human annotator.

## D6. Timeline, status and change log

**Planned:** analysis in week 5, judge audit in week 6, figures in week 7, presentation
12/17.

**Done:** the pipeline and the design extension were built first, generation and analysis
first finished on 12/03, and the final-review corrections were completed on 2026-12-15,
in time for the 12/17 presentation slot. The final review changed or explicitly logged
the following: held-out success@k now scored on the untouched last 8 seeds rather than
extrapolated from the first-half success rate (D9); prompt-cluster bootstrap CIs for the
audit (including the response-curve block), per-N ICC and reachability (D9); matched-k = 8
reachability added for both models (D9); exact one-sided 95% Clopper-Pearson zero-success
bounds replace the rule of three (17.1% for 0/16 and 31.2% for 0/8; D9); threshold
sensitivity actually run at 0.15/0.25/0.5 (D5); the audit re-run on 400 human labels from
one annotator, with the earlier AI labels kept for comparison and the proposal's
two-annotator criterion recorded as partly met (D2); the sample composition
corrected to main-only, 200 per model, deterministic lowest seeds, not
correctness-enriched (D3); RQ4 restricted to SD1.5 at N = 4/8 and marked exploratory
(D8); the 2x decision rule and joint effectiveness rule marked as heuristics not written in the
proposal, with untested cells labelled (D10); analysis-plan substitutions and omitted deliverables
recorded (D7); reproduction commands, blind labeling tooling, paired label assembly,
requirements pins and tests updated. All temporary placeholder statuses were removed.

## D7. Analysis-plan substitutions and omitted analyses

**Planned:** (1) response curve fitted as a negative-binomial mixed model
`count ~ N * model` with a random intercept per prompt; (2) variance decomposition by
prompt and prompt within N, plus distribution entropy and stable-wrong-mode share;
(3) reachability/success@k split by reachable versus unreachable prompts; (4) paired
intervention contrasts on both intercept and slope; (5) a decision rule estimating k0 and
the expected cost per success; (6) error anatomy from human labels (omission, merge,
occlusion, duplicate/reflection, category substitution), including reachable versus
unreachable differences; (7) all headline results reported under both the detector and
human labels.

**Done:** (1) RQ1 is an OLS slope of the prompt-mean count on N with a prompt-cluster
bootstrap; no negative-binomial mixed model or dispersion estimate was fitted. (2) ICC(1)
is computed per N and pooled with prompt-cluster bootstrap CIs, and the stable-wrong-mode
share is reported, but no per-prompt entropy is computed. (3) There is no
reachable-versus-unreachable success@k split; overall sampled-k and the held-out split
are reported (D9). (4) There are no intercept or slope treatment contrasts; RQ4 contrasts
are pooled and per-N differences in exact rate and mean count (D8). (5) The decision rule
is a 2x heuristic rather than an estimated k0 (D10). (6) No instance-level error
anatomy was done; the human labels are main-arm only. (7) Only the main-arm audit subset
has human labels; the headline full-bank results are detector-only.

**H1 wording:** the proposal defined H1 as sublinear growth that saturates, with a slope
well below 1, not as slope = 0. The observed full main-arm detector slopes are 0.89
[0.70, 1.10] on SD1.5 and 1.28 [1.06, 1.53] on SDXL, and the human-label slopes on the
labelled subset are 1.24 [0.89, 1.73] (SD1.5) and 1.52 [1.16, 2.00] (SDXL). H1's
sublinear/saturating prediction is not supported; SDXL overshoots. The SD1.5
reference-label interval includes 1, so "the model ignores the number" would also be a
misreading of H1, and we do not claim a universal within-1.3-object result.

**Why:** the remaining time and hardware went into the main-arm bank, the label audit
and the intervention arms; the OLS prompt-mean slope with a prompt-cluster bootstrap is
simple and respects the prompt-level clustering; missing analyses are recorded here
rather than implied away.

**What it costs:** there is no mixed-model over/under-dispersion estimate, no entropy
analysis, no reachable-versus-unreachable curve split, no treatment intercept/slope
model, no instance-level error anatomy and no label validation outside the main-arm
audit. Claims are narrowed accordingly.

## D8. RQ4 coverage and contrasts

**Planned:** minimal-pair and layout arms for both models (8 seeds each), with paired
contrasts on intercept and slope; RQ4 asks whether minimal prompt changes alter the
intercept, the slope, or neither. The proposal and the proposal talk named the layout hint as a
**grid** (for example "arranged in a 4×1 grid"), and the talk's decision rule offered
"retry, rephrase, or use a grid".

**Done:** the phrasing (4 extra templates), scene (2 extra levels) and layout (single row)
arms were generated and judged for **SD1.5**, and only at **N in {4, 8}**. After the final
talk the **phrasing arm** (the same 4 templates, 80 prompts x 8 seeds = 640 images) was
also run on **FLUX.1-schnell** (`notebooks/kaggle_flux_phrasing.ipynb`, 4-bit NF4); FLUX.1-schnell
has no scene or layout arm, and SDXL has the main arm only. The layout arm uses "arranged in a single row" instead of a
grid, so **no grid prompt was tested**; the single-row result (section 6 of the report)
says nothing about whether a grid helps, and the final decision rule therefore offers
retry or a scene/phrasing change, not a grid. All intervention outcomes use YOLO counts. `countprobe/analyze_interventions.py`
computes pooled and per-N paired contrasts in exact rate, mean count and images per
success against the numeral/plain/no-layout reference cell, paired on category x N with
a 95% prompt-cluster bootstrap. The effectiveness rule is a heuristic set before the intervention
results were analysed but not written in the proposal (a level is "effective" only when both the exact-rate and mean-count
intervals exclude 0); all contrasts are exploratory, with no multiplicity correction.
The tested cells are SD1.5 and FLUX.1-schnell at N = 4 and N = 8 (21 contrasts on SD1.5,
12 phrasing contrasts on FLUX.1-schnell); the other N on both models and every SDXL
cell are marked `tested=false` / `not tested` in `decision_rule.md` and
`interventions.json`. No intercept/slope treatment model was fitted.

**Why:** there was not enough generation budget to add SDXL intervention arms, the FLUX.1-schnell
scene and layout arms, or more N levels; the main arm took priority, the phrasing arm was
the one most worth repeating on FLUX.1-schnell, and the contrast step compares the arms that exist.

**What it costs:** RQ4 findings are conditional on SD1.5 (all three arms) and FLUX.1-schnell
(phrasing only), N = 4/8 and YOLO counts; they cannot be generalised to SDXL, to scene or
layout changes on FLUX.1-schnell, to other requested counts, or to the human labels. The
proposal's intercept/slope test is not performed. No pooled level or per-N cell meets the
joint effectiveness heuristic at the primary threshold 0.25; casual phrasing meets it at
0.15 but not at 0.25 or 0.5, so no intervention is claimed to be robustly effective. None
of the 12 FLUX.1-schnell phrasing contrasts meets it either, and the 2x rule keeps retry
in both FLUX.1-schnell cells (word 0.97x at N = 4, casual 1.38x at N = 8).

## D9. Held-out success and reachability reporting

**Planned:** an 8/8 seed split estimating each prompt's success probability on 8 seeds
and evaluating success@k on the held-out 8, with in-sample and held-out curves reported
together; success@k curves split by reachable versus unreachable prompts; a 0/16 bound
via the rule of three (~19%).

**Done:** held-out success@k is now **scored on the untouched last 8 seeds** of each
prompt that has at least 16 seeds (SD1.5 only), using the hypergeometric formula on the
observed last-8 exact outcomes averaged over prompts; there is no p_hat extrapolation and
no Laplace smoothing. SDXL has only 8 seeds per prompt, so `heldout_success` is null for
SDXL and there is no 8/8 split. Held-out success@8 is 1.000 at N = 2, 0.800 at N = 4,
0.600 at N = 6, 0.400 at N = 8 and 0.500 at N = 10; held-out success@4 is 0.967 at N = 2,
0.200 at N = 8 and 0.279 at N = 10. Because the last-8 outcomes are still observed, this
is a split-sample check rather than a prospective forecast.

Sampled-k reachability is 0.914 [0.825, 0.960] for SD1.5 (k = 16) and 0.829 [0.724, 0.899]
for SDXL (k = 8). At matched k = 8 both are 0.829 [0.724, 0.899] using the first 8 seeds;
SD1.5's all-8-subset average is 0.783 [0.712, 0.848]. A 0/16 prompt has an **exact
one-sided 95% Clopper-Pearson upper bound of 17.1%** on its per-seed success probability
and a 0/8 prompt 31.2% (`p_upper = 1 - alpha^(1/n)`, alpha = 0.05); the rule of three
(19% / 37%) is not used. Reachable/unreachable prompt rates use Wilson intervals over
prompts; success@k uses prompt-cluster bootstrap intervals; ICC per N uses prompt-cluster
bootstrap intervals; the SD1.5 per-N ICC intervals exclude 0 at N = 5, 6, 8 and 10, while
all SDXL per-N ICC intervals include 0.

**Why:** the proposal correctly flagged the circularity of scoring resampling on the seeds
that defined reachability, and the final review replaced an earlier placeholder that
extrapolated held-out success from the first-half success rate. Exact Clopper-Pearson
bounds are more accurate than the rule of three and were used in the figures and text.

**What it costs:** there is no held-out check for SDXL and no reachable/unreachable
success@k split. Held-out success@k is a split-sample quantity, not a prospective
prediction, and 0/16 or 0/8 remains a bound rather than proof of impossibility.
Reachability is detector-only; the main-arm human label subset does not validate it.

## D10. Decision rule, effectiveness rule and cost claims

**Planned:** a decision rule combining reachability and cost that estimates a threshold
k0 and expected cost per success, recommending resampling within k0 and restructuring
otherwise.

**Done:** the decision table uses a **2x policy heuristic**, set before the intervention
results were analysed but not written in the proposal (so it is not pre-registered): a
remedy is recommended only when its empirical success probability is at least 2x the
retry reference's; otherwise retry is kept. The 2x factor is not a cost-minimising rule.
The joint effectiveness rule (exact-rate and mean-count 95% intervals both exclude 0) was
set at the same time. Both rules are in `countprobe/analyze_interventions.py` from commit
`4538e06` (2026-12-03 02:15), before the first intervention results were written
(`f175054`, 06:46 the same day). A revision on 2026-12-15 had labelled them post-hoc; on
2026-12-30 the team confirmed they were set before the results and the wording was
corrected. Untested cells are marked `tested=false` / `not tested`; retry is the
reference there and no alternative comparison is claimed. At the primary threshold 0.25
on SD1.5, the tested costs are: N = 4 retry 0.300 exact / 3.3 images per success against
cluttered 0.3125 / 3.2; N = 8 retry 0.09375 / 10.7 against word 0.125 / 8.0 (realistic also
reached 0.125 before the car realistic cell was excluded; without it, 0.111).
In both cells the alternative is slightly cheaper in images/success but below 2x, so the
heuristic keeps retry. **Retry is not free**, and "keep retry" is a statement about this
heuristic, not a claim that retrying dominates on cost. The stopping heuristic uses the
0/16 bound: a prompt that has never succeeded in 16 seeds has a 17.1% exact one-sided 95%
upper bound on its per-seed success probability (31.2% for 0/8).

**Why:** the proposal's k0/cost optimisation was not operationalised in time; the 2x
heuristic makes the recommendation explicit and auditable, and the results did not
support a universal prompt-side remedy.

**What it costs:** the 2x factor is arbitrary, not in the proposal, and can keep retry when an
alternative has fewer images per success; no k0 is estimated and no cost-minimising
optimisation is performed. The rule covers only the tested SD1.5 cells at N = 4 and 8;
no claim is made for untested model x N cells.

## Car realistic-scene cell excluded (decided after the run)

The car realistic scene reads "parked on a street with buildings and other cars in the
background". The prompt itself asks for other cars, so a count of cars cannot be matched
to the requested N. `countprobe/analyze_interventions.py` drops this cell (8 images per N)
before every table, contrast and figure (`EXCLUDED_CELLS`, recorded in
`interventions.json`). With the cell included, the realistic-scene exact-rate difference
at N = 8 was +0.031 [-0.075, +0.138]; without it, +0.014 [-0.097, +0.125]. No conclusion
of the report changes.

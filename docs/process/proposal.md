# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

**Course:** I2ML 2026 — Term Project (Investigation Track)
**Proposal due:** 2026-11-03
**Team:** 4–6 students (names/TBD — fill in before submission)

| Role | Member | Responsibility |
|---|---|---|
| Lead / coordination | TBD | schedule, integration, report |
| Sampling infra | TBD | model runners, seed control, image bank |
| Evaluation & annotation | TBD | judges, human study, agreement analysis |
| Interventions | TBD | minimal pairs, layout condition |
| Analysis & writing | TBD | variance decomposition, figures, guidelines |

---

## 1. Motivation and problem statement

Ask a text-to-image model for "seven apples" and you may get five, or nine, or a pile
where instances merge. Count errors are not cosmetic: product photography, icon sets,
educational figures, storyboards, and synthetic training data all assume "N items".

The descriptive facts are established. T2ICountBench (Guo et al., 2026) reports that no
model exceeds 50% average accuracy at counts 1–15, dropping below 10% beyond 10 objects.
GenEval 2 (Kamath et al., 2025) shows counting is still the weakest skill even for
state-of-the-art models (~70% for Gemini 2.5 Flash Image). A concurrent benchmark,
NumBench (Wadhwa et al., 2026), maps counting accuracy at 640k prompts, scoring each
prompt once and reporting no seed-level analysis. We deliberately do not duplicate that
descriptive question.

What none of these designs can tell us is the thing a user needs to know:

> When the count is wrong, **is it the prompt or the dice roll?**
> Is this a prompt the model can never satisfy, or one that succeeds if you try again?

That distinction decides the remedy. If failure is a seed-level lottery, resampling with
a verifier (best-of-k) is cheap and effective. If failure is a stable property of the
prompt, resampling wastes compute and the user must restructure the scene (layout,
region control, editing). Today practitioners guess, and the literature reports only
aggregate accuracy — which is compatible with both worlds.

Three specific gaps follow:

1. **No number-response curve.** Papers report P(correct | N). They do not report
   E[k̂ | N] — whether the generated count moves with the requested number at all, and
   with what slope. A model can be 30% "accurate" while essentially ignoring N.
2. **No variance decomposition.** With one to four samples per prompt, between-prompt
   (structural) and within-prompt (seed) variance are confounded. The ratio is exactly
   what determines whether resampling can work.
3. **No reachability analysis.** For a given prompt, does *any* seed succeed? Prompts
   that are unreachable within k samples are a different failure class from prompts that
   succeed occasionally, and they need a different fix.

**Research questions.**
- RQ1: How does the generated count respond to the requested number (slope, saturation,
  over/under-dispersion), and does it differ between models?
- RQ2: How much of the count variance is between-prompt versus within-prompt (seed)?
- RQ3: What fraction of prompts are unreachable within k = 16 seeds (operationally:
  0/16 successes, with a binomial upper bound), and how do success@k curves differ for
  reachable versus unreachable prompts?
- RQ4: Do minimal prompt changes (numeral vs word vs "exactly", layout hint) change the
  intercept, the slope, or neither — and what does that imply for the remedy?

**Hypotheses.**
- H1 (number insensitivity): E[k̂ | N] grows sublinearly and saturates; the slope is well
  below 1, especially for N ≥ 6.
- H2 (structural failure): a substantial share of prompts is unreachable at k = 16, so
  count errors are not merely seed noise; ICC (between-prompt variance share) is high.
- H3 (reachability bounds resampling): best-of-k gains concentrate on reachable prompts;
  for unreachable prompts, extra samples yield ~zero return.
- H4 (phrasing vs layout): phrasing (numeral/word/explicit) shifts the intercept only;
  an explicit layout hint changes the slope, because it changes spatial capacity.

---

## 2. Proposed approach

### 2.1 Models under investigation

Runnable on an 8 GB consumer GPU (RTX 5060 laptop):

1. **Stable Diffusion 1.5** — weak anchor, 512 px, fast.
2. **SDXL Base 1.0** — stronger open anchor, 768 px (640 px fallback if VRAM is tight).

No fine-tuning, no white-box access. The object of study is observable behavior under
repeated sampling.

**Resources.** ~3,500 images total, ~3 GPU-hours on one RTX 5060, no paid API.
Human labeling: 400 images × 2 annotators ≈ 2 person-hours.

### 2.2 Sampling design

The unit of analysis is the **prompt × seed distribution**, not the prompt.

**Main grid.** 10 categories (apple, banana, cup, bottle, book, chair, car, dog, cat,
umbrella) × 7 counts (2, 3, 4, 5, 6, 8, 10) = 70 prompts, **k = 16 fixed seeds**
= 1,120 images per model, 2,240 total.

**Minimal-pair set.** 10 categories × counts {4, 8} × 3 phrasings
(numeral / word / "exactly N, no more, no fewer") = 60 prompts × 8 seeds
= 480 images per model. Isolates the effect of the number token's surface form.

**Layout condition.** The same 20 prompts (10 categories × {4, 8}) with an explicit grid
instruction ("arranged in a 4×1 grid") × 8 seeds = 160 images per model. Tests whether
the slope can be changed by prompt-side spatial structure.

Total ≈ 1,760 images per model, ~3,500 overall.

### 2.3 Measurement

- **Primary judge:** YOLO11-x (COCO classes) at two confidence thresholds, applied to
  every image. Counts are extracted per category.
- **Calibration:** 400 images (200 per model), stratified over N and over
  judge–human disagreement, labeled by 2 annotators with exact count + instance-level
  error type (omission, merge, occlusion, duplicate/reflection, category substitution).
  Reported: Cohen's κ, judge bias by N and clutter. All headline results are reported
  under both the detector and the human labels; if they disagree, the human labels win.
- **Metrics:** E[k̂ | N], slope of E[k̂] on N, signed bias, over/under-dispersion,
  ICC, reachability rate, success@k, images per success, judge–human agreement.

### 2.4 Analysis plan

1. **Response curve.** Fit `k̂ ~ N * model` with a negative-binomial mixed model
   (random intercept per prompt); report the slope with bootstrap CIs over prompts.
   Plot E[k̂] vs N against the identity line.
2. **Variance decomposition.** One-way random-effects decomposition of `k̂` by prompt
   (and by prompt within N): ICC = between-prompt variance / total. Also report the
   per-prompt distribution entropy and the fraction of prompts whose distribution is
   concentrated on a single wrong count (a "stable wrong mode").
3. **Reachability and success@k.** For each prompt, whether any of the 16 seeds is
   exact; success@k for k = 1…16; split curves by reachable/unreachable. "Unreachable"
   means 0/16 observed; we attach a 95% binomial upper bound (≈19% via the rule of three)
   rather than claiming impossibility. To avoid a circular resampling claim, estimate each
   prompt's success probability on 8 seeds and evaluate success@k on the held-out 8; report
   the in-sample and held-out curves together. Report images-per-success as a function
   of N.
4. **Minimal pairs and layout.** Paired contrasts (same category, same N, different
   phrasing), and layout vs no-layout, on both intercept and slope.
5. **Decision rule.** Combine reachability and cost: if a prompt succeeds within k₀
   samples, resample; if not, restructure. Estimate k₀ and the expected cost per
   success for each N and model.
6. **Error anatomy.** From human labels: which error types dominate, and whether they
   differ between reachable and unreachable prompts.

---

## 3. Expected results and evaluation plan

Expected:

1. **Number-response curves** for SD1.5 and SDXL with estimated slopes well below 1,
   and a saturation count per model (the N beyond which extra requests buy nothing).
2. **A variance decomposition**: the share of count variance that is prompt-structural
   versus seed-level, with CIs.
3. **Reachability statistics**: the fraction of prompts that never succeed in 16 seeds,
   stratified by N, and the resulting success@k curves.
4. **A decision rule with numbers**: expected images per success when resampling, and
   the point at which resampling should be abandoned for restructuring.
5. **A judge audit** on 400 human-labeled images, with detector bias by count.

Success criteria for the project:
- ≥ 400 human labels with κ ≥ 0.6; documented adjudication.
- Slope and ICC estimated with bootstrap CIs over prompts (not images).
- A reachability/success@k analysis with an 8/8 seed split, so the "does resampling help"
  claim is not circular.
- Reproducible code: one command regenerates every figure from cached artifacts.

Evaluation logic: we will report negative results explicitly (e.g., if the slope is near
1, H1 fails and the story shifts to reachability and judge bias), and we will report all
headline numbers under both judges.

---

## 4. Timetable and division of work

| Week | Dates | Milestone | Owner |
|---|---|---|---|
| W1 | 10/21–10/27 | Env; diagnostic pilot (3 prompts × 16 seeds); finalize design | Infra |
| W2 | 10/28–11/03 | **Proposal due 11/03**; 3-min talk; SD1.5 main grid | All |
| W3 | 11/04–11/10 | SDXL main grid; judge calibration; human labels batch 1 | Infra + Eval |
| W4 | 11/11–11/17 | Minimal pairs + layout condition; labels batch 2 | Interv. + Eval |
| W5 | 11/18–11/24 | Response curves, ICC, reachability, success@k | Analysis |
| W6 | 11/25–12/01 | Judge audit; decision rule; first full draft | Analysis |
| W7 | 12/02–12/08 | Figures, code cleanup, internal review | All |
| W8 | 12/09–12/16 | Final report, rehearsal, **presentation 12/17** | All |
| — | 12/22, 12/24 | Backup slots / revisions | All |

Work split: sampling infra (1), judges + human study (1–2), minimal-pair/layout
experiments (1), statistics + figures (1), writing + coordination (1). Everyone annotates.

**Risks and mitigations.**
- *Slope turns out near 1, weakening H1* → the project pivots to reachability, variance
  decomposition, and judge bias, which do not depend on the slope being small.
- *8 GB VRAM cannot hold SDXL at 768* → 640 px with attention slicing; document it.
- *Detector domain gap* → human audit is a first-class deliverable; two-judge reporting.
- *Prompt-level clusters* → bootstrap over prompts, not images; mixed models with prompt
  random effects.
- *Scope creep* → no training, no white-box methods, fixed intervention list.

---

## 5. Relation to the Investigation Track

The track asks to identify a model's limitations, analyze when and why it fails, and
propose/evaluate solutions or practical guidelines. This project isolates a failure that
is known to be severe, then asks a diagnostic question the existing accuracy benchmarks
are not designed to answer: whether the failure lives in the prompt or in the seed. The
output is not a new generator or another leaderboard, but a decomposition, a reachability
test, and a cost-based rule for when to resample and when to restructure.

**References** (full notes in `docs/process/literature_review.md`): Ghosh et al. 2023 (GenEval);
Kamath et al. 2025 (GenEval 2); Guo et al. 2026 (T2ICountBench); Wadhwa et al. 2026
(NumBench); Binyamin et al. 2025 (CountGen); Li et al. 2025 (CountDiffusion); Lee et al.
2025 (CountCluster); Boo et al. 2025 (CountSteer); Mondal et al. 2026 (CountLoop).

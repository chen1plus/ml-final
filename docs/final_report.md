# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

**Team 22:** 陳奕嘉, 謝承軒, 王品媛, 黃羿慈
**Course:** I2ML 2026, Term Project (Investigation Track), National Tsing Hua University
**Date:** December 30, 2026

Every number in this report comes from the versioned artifacts under `results/`; Appendix E lists which file each one comes from and how to regenerate it.

---

## Abstract

Text-to-image models often draw the wrong number of objects. Benchmarks report how often this happens, but not whether a wrong count is a property of the prompt or of the random seed, two cases that call for opposite remedies (retry versus restructure). We generate 2,800 images (10 object categories, 7 requested counts, 16 seeds per prompt on SD1.5 and 8 on SDXL), decompose count variance, measure reachability and success@k, and audit the YOLO counter against 400 blind human counts. On SD1.5, exact-count accuracy falls from 0.61 to 0.09 as the requested count grows from 2 to 10. Within-count ICC is at most 0.25 for N ≤ 5 and about 0.33 at N = 6–8, so small-count failures are mostly seed luck. Retrying costs 1.6 images per exact image at N = 2 but 11.4 at N = 10, and none of the prompt rewordings we tested raised exact-count accuracy. YOLO under-counts large piles, so response-curve slopes depend on the instrument, while the accuracy trend does not. After the final talk we repeated the main arm on a newer architecture, FLUX.1-schnell (560 images, 4-bit, with 100 more blind human counts). Its slope is close to 1 (YOLO 0.97, human 1.07, and here the detector does not distort it), its exact-count accuracy is higher at every count under YOLO (0.41 overall against 0.28 and 0.31 at 8 seeds), yet still at most 0.36 for N ≥ 6; seed luck remains the largest share of the error and retrying is cheaper, but answers are more consistent per prompt. We also tested rewording the prompt on FLUX.1-schnell (e.g. spelling out the number or adding "exactly"; 640 images); it did not raise accuracy either.

Code, counts and labels: <https://github.com/chen1plus/ml-final>.

---

## 1. Introduction

Ask Stable Diffusion 1.5 for "A photo of 8 apples on a plain white table." and it can return eighteen (Figure 1). The apples are well drawn and the scene is plausible; only the number is wrong.

Counting is one of the weakest skills of text-to-image models, and existing benchmarks report mainly *how often* a prompt fails. A single score per prompt cannot separate two situations that call for opposite advice: the model *can* draw six apples and this seed drew five, so retrying helps; or the model never draws six apples for this prompt within a practical number of tries, so resampling wastes compute and the prompt needs restructuring. Telling them apart requires repeated sampling of the *same* prompt and a look at the whole distribution. We therefore ask, when a count is wrong, whether the failure belongs to the prompt or to the seed.

We ask four research questions:

- **RQ1.** Does the generated count follow the requested number N, and does this differ by model?
- **RQ2.** Is a count error structural (a property of the prompt) or a lottery (a property of the seed)?
- **RQ3.** Which prompts never succeed, and what does resampling buy?
- **RQ4.** Do prompt-side changes (wording, scene, layout) help?

<p align="center"><img src="figures/apples_motivation.png" width="320" alt="SD1.5 image of about eighteen apples for an eight-apple prompt"></p>

*Figure 1. Motivating example from the image bank: SD1.5, prompt "A photo of 8 apples on a plain white table.", seed 3015801 (`apple_n8_numeral_plain_s3015801`). Requested 8; the human count is 18 and YOLO counts 17.*

### Summary of findings

- **RQ1.** The count tracks the request, but is widely dispersed. YOLO response slopes are 0.89 (95% CI 0.70–1.10) on SD1.5 and 1.28 (1.06–1.53) on SDXL; exact-count accuracy falls from 0.61 to 0.09 on SD1.5 and from 0.74 to 0.12 on SDXL as N goes from 2 to 10.
- **RQ2.** Within-count ICC on SD1.5 is at most 0.25 for N ≤ 5 and about 0.33 at N = 6–8: small-count failures are mostly seed luck. No SDXL per-N interval excludes zero.
- **RQ3.** 91.4% of SD1.5 prompts (16 seeds) and 82.9% of SDXL prompts (8 seeds) are reachable. Retrying costs 1.6 images per exact image at N = 2 and 11.4 at N = 10 on SD1.5.
- **RQ4.** Wording moves the YOLO count ("exactly N": +1.40; cluttered table: −1.37) but none of the 21 contrasts on SD1.5 raised exact-count accuracy; on FLUX.1-schnell, rewording (12 contrasts) barely changes the number of objects drawn and does not raise accuracy either.
- **Audit.** YOLO under-counts large piles (bias −2.74 at N = 10). The accuracy trend survives; the response-curve slope is instrument-sensitive.
- **A newer model.** On FLUX.1-schnell the slope is close to 1 (0.97, 0.85–1.09) and the detector does not bias it; exact-count accuracy is higher (0.41 vs. 0.28/0.31 at 8 seeds) but still low at large N. Seed luck still dominates (about 62% of the error variance) and every prompt is reachable in 8 seeds at N = 10, but within-count ICC is higher (0.23–0.65), partly because YOLO misreads bunched or stacked objects.

---

## 2. Related Work

GenEval 2 [7] finds that counting, together with spatial and transitive-verb relations, remains among the hardest skills even for the strongest models (counting 70.1% for Gemini 2.5 Flash Image and 28.7% for SDXL). T2ICountBench [5] evaluates 15 models on 1–15 objects with five human annotators, drawing four images per prompt and scoring a prompt as successful if at least one of the four has the exact count; its best model (Imagen-3) reaches 43%, a prompt-level success rate under a four-sample budget, not per-image accuracy. NumBench [13] evaluates nine systems on 640,000 prompts with counts 1–100 (four images per prompt; commercial systems on a 3,200-prompt subset) and finds that the requested count is the dominant source of difficulty, ahead of layout, composition and appearance.

**Gap.** These benchmarks report prompt-level accuracies or success rates under small fixed sampling budgets. Even where several images are drawn per prompt, they are collapsed into one prompt-level score. None of the designs above reports the **prompt × seed distribution**: how many of a fixed prompt's seeds succeed, what share of count variance lies between prompts rather than between seeds of one prompt, or which prompts never succeed within a budget.

---

## 3. Method

### 3.1 Sampling design

Each prompt has the form "A photo of N *objects* on a plain white table." We use ten COCO categories [8] (apple, banana, cup, bottle, book, chair, car, dog, cat, umbrella) so that a COCO detector can serve as the automatic counter, and seven requested counts N ∈ {2, 3, 4, 5, 6, 8, 10}. Seeds are deterministic per prompt, so the image bank is exactly reproducible. Table 1 lists the four arms.

*Table 1. Sampling design (images per model). Seeds: 16 on SD1.5, 8 on SDXL and FLUX.1-schnell for the main arm; 8 for all other arms. The original bank is 2,800 images; with the FLUX.1-schnell main arm it is 3,360, and with the FLUX.1-schnell phrasing arm 4,000. FLUX.1-schnell uses the same seeds as SDXL.*

| Arm | Prompts | Seeds | SD1.5 | SDXL | FLUX | Question |
|---|---|---|---:|---:|---:|---|
| main | 10 categories × 7 counts (70) | 16 / 8 / 8 | 1,120 | 560 | 560 | RQ1–RQ3 |
| phrasing | 10 × {4, 8} × 4 templates (80) | 8 | 640 | – | 640 | RQ4 |
| scene | 10 × {4, 8} × 2 scenes (40) | 8 | 320 | – | – | RQ4 |
| layout | 10 × {4, 8}, "single row" (20) | 8 | 160 | – | – | RQ4 |

**Prompt variants (RQ4).** The five phrasing templates are numeral (the reference), word, explicit ("exactly N … no more, no fewer"), collection ("a set of N") and casual ("Can you show me a picture with N …"). The three scenes are a plain white table (the reference), a cluttered wooden table with other objects around, and a category-specific realistic location (e.g. apples "on a kitchen counter next to a cutting board and a bowl"). The layout arm appends "arranged in a single row". The realistic scene for cars reads "parked on a street with buildings and other cars in the background". That prompt itself asks for other cars, so a count of cars cannot be matched to the requested N. The car realistic cell (8 images per N) is therefore left out of every intervention analysis, a decision made after seeing the results. With it included, the realistic-scene exact-rate difference at N = 8 is +0.031; without it, +0.014.

### 3.2 Models and generation

SD1.5 [11] generates 512 px images and SDXL [9] 768 px images. Both start from an image of pure noise and remove the noise over 24 steps; the guidance strength (how strictly the image follows the prompt; higher is stricter) is 7.0; and they run in half precision (fp16) to save GPU memory. Everything ran on one RTX 4060 Laptop GPU (8 GB). SDXL is slower (about 11.6 s per image against 3.6 s for SD1.5), so it ran the main arm only. Both models' weights were downloaded from Hugging Face: SD1.5 from `stable-diffusion-v1-5/stable-diffusion-v1-5` and SDXL from `stabilityai/stable-diffusion-xl-base-1.0`.

**A third, newer model.** After the final talk the TA suggested testing a more advanced model. Commercial image services such as Gemini are paid and cannot redraw the same image from a fixed seed, so we used the open FLUX.1-schnell [1] (`black-forest-labs/FLUX.1-schnell`, released August 2024). It is much larger than the SD models (12 billion parameters) and built differently: a transformer replaces SD's U-Net, and a stronger text encoder (T5-XXL [10]) is added to CLIP, so it understands prompts better. The model is "distilled" from a larger one, which teaches it to draw in very few steps: it needs only 4 denoising steps (the SD models use 24) and no extra prompt guidance (guidance 0, the officially recommended setting). It ran the main arm (70 prompts × 8 seeds, the same seeds as SDXL) and the phrasing arm (80 prompts × 8 seeds) at 768 px on a free Kaggle T4 GPU (16 GB). The full model does not fit in 16 GB of GPU memory, so we compressed the transformer and T5-XXL to 4 bits (NF4 quantisation [4]) and moved parts not in use to CPU memory; each image took about 22–24 s (on one GPU: 209 min for the main arm, 253 min for the phrasing arm). The compressed model may differ slightly from the original full-precision one, which is a deviation of this study. FLUX.1-schnell is a 2024 open model, not a current state-of-the-art commercial system, so our results cannot be carried over directly to commercial models such as Gemini.

### 3.3 Counting and human audit

Every image is counted by YOLO11x [6] at confidence 0.25 (0.15 and 0.5 as sensitivity checks). Because a detector is a measuring tool, 400 main-arm images (200 per model, spread evenly over the seven counts) were counted by hand by two annotators independently, blind to the requested count. Images are drawn round-robin over categories from the lowest 2–3 seeds of each prompt, and shown on blind contact sheets with only an image id and the category. The recorded count is the number of distinct visible instances of the requested category; a partly occluded or frame-cut instance counts if it is identifiable, and a cut fruit counts once per visible piece. An earlier AI-generated label set on the same 400 images (exact agreement with the human labels 0.57, quadratic-weighted κ 0.92) is kept for comparison only.

For FLUX.1-schnell, 100 more main-arm images were drawn with the same sampler (14–15 per N, round-robin over categories) and counted blind with the same sheet and rules by the same two annotators, each independently. Eight images that had been seen un-blinded during a spot check were excluded before sampling. These labels are audited separately (Section 4.1) and are not pooled into the 400.

The two annotators' counts agree closely: 87.6% of the 500 images match exactly and 93.6% within one; the quadratic-weighted κ is 0.95 (SD 0.95, FLUX.1-schnell 0.95) and the unweighted Cohen's κ is 0.86, both above the proposal's κ ≥ 0.6 criterion. Disagreement concentrates at large counts: on the SD images 90–96% match exactly for N ≤ 5 but 72% at N = 10, where the second annotator counts 1.29 more on average. Because the two differ little, every audit number uses the first annotator's count.

### 3.4 Metrics

Let k̂ be the counted number of objects in an image.

**Response slope (RQ1).** OLS slope of the prompt-mean count on N, with a 95% prompt-cluster bootstrap interval. A slope of 1 means one more requested object gives one more drawn object.

**Prompt versus seed (RQ2).** One-way random-effects ICC(1) [12], computed within each N:

$$\mathrm{ICC} = \frac{\sigma^2_{\text{between prompts}}}{\sigma^2_{\text{between prompts}} + \sigma^2_{\text{within prompt}}}$$

If all values of N were pooled, the simple fact that a request for 10 objects yields more objects than a request for 2 would also count as a difference between prompts and make the ICC look too high; we therefore compare prompts only within the same N and report the ICC for each N.

**Reachability and success@k (RQ3).** A prompt is *reachable* if at least one of its seeds is exact. Success@k is the probability that at least one of k draws is exact; for SD1.5 we also report it on the untouched last eight seeds. The cost of resampling is computed separately for each model and N:

$$\text{images per success} = \frac{1}{\text{exact rate}}.$$

This is an average over all prompts at that N; it does not mean every prompt needs that many tries, since some prompts succeed quickly and others almost never do. We do not compute a separate number for each prompt, because a user cannot tell in advance whether a prompt is easy or hard, each prompt has only 8–16 seeds, too few for a reliable estimate, and a prompt that never succeeded would need infinitely many images. Differences between prompts are handled instead by reachability, success@k and the stopping rule below. If a prompt fails on all n seeds, we cannot conclude that its success probability is zero, but we can bound it: with 95% confidence its per-seed success probability is at most 1 − 0.05^(1/n) (Clopper–Pearson upper bound [2]; about 17.1% after 16 failures and 31.2% after 8). This is only an upper limit, not proof that the prompt can never succeed.

**Interventions (RQ4).** Each rewording is compared with the original wording (numeral, plain white table, no layout instruction), using only images of the same category and the same N; confidence intervals come from a bootstrap that resamples whole prompts. Each of the 7 rewordings is compared three times (pooled over N, at N = 4 and at N = 8), giving 21 comparisons. With this many comparisons, some can look significant by chance alone; the strict remedy is a multiple-comparison correction (e.g. Bonferroni), which makes the threshold for each comparison stricter. A correction can only make results harder to reach significance. Since no rewording raises exact-count accuracy even under the looser, uncorrected threshold (Section 6), a correction would not change this conclusion, so we did not compute corrected results and treat these comparisons as exploratory. We judge a rewording with two rules. The first is the joint-effectiveness rule: to count as "effective", its effects on both the exact rate and the mean count must have confidence intervals that exclude zero. The second is the 2× rule: we recommend a rewording over retrying only if its success rate is at least twice that of retrying.

---

## 4. Auditing the Counter

YOLO under-counts large piles, the accuracy trend survives the change of instrument, and the response-curve slope is instrument-sensitive. Agreement between YOLO and the human counts is summarised by exact agreement, signed bias, mean absolute error and Cohen's κ [3]. These are detector–human agreement, not inter-human agreement (for which see Section 3.3).

*Table 2. YOLO versus human counts on the 400 audited images (both models pooled). Agreement is the fraction of images where the two counts are equal; it is not exact-count accuracy. Bias is YOLO minus human; intervals are 95% prompt-cluster bootstraps.*

| N | images | agreement | bias [95% CI] | MAE |
|---:|---:|---:|---|---:|
| 2 | 56 | 0.80 | −0.11 [−0.33, 0.11] | 0.29 |
| 3 | 56 | 0.70 | +0.07 [−0.09, 0.26] | 0.36 |
| 4 | 56 | 0.61 | −0.50 [−0.96, −0.09] | 0.79 |
| 5 | 58 | 0.66 | −0.60 [−1.58, 0.09] | 1.05 |
| 6 | 58 | 0.50 | −1.31 [−3.28, −0.12] | 1.90 |
| 8 | 58 | 0.34 | −0.79 [−1.97, 0.22] | 2.00 |
| 10 | 58 | 0.34 | −2.74 [−5.07, −0.92] | 3.33 |

![Detector bias by requested count](figures/judge_bias_by_n.png)

*Figure 2. Detector bias against the human count, by requested count.*

Over all 400 images, YOLO and the human annotators give exactly the same number on 56% of them (95% CI 0.51–0.61), so nearly half differ by at least one object. On average YOLO counts 0.87 objects fewer than the humans (signed bias −0.87, −1.34 to −0.46); the whole interval is below zero, so YOLO does undercount. Ignoring the direction, the average miss is 1.40 objects per image (MAE). The larger the requested count, the larger YOLO's error: MAE rises from 0.29 objects at N = 2 to 3.33 at N = 10, and the bias also tends to grow more negative, though not at every step (Table 2). Asked only whether an image has the right count, YOLO and the humans agree well: after removing chance agreement, Cohen's κ is 0.61 (0.52–0.69). Computed separately for each N, κ is only 0.28–0.50 at high N and unstable, because few images are right there, so one or two disagreements move it a lot.

**What changes and what does not.** *The accuracy trend survives.* The exact-rate slope against N is −0.0605 (95% CI −0.0765 to −0.0426) for the detector and −0.0615 (−0.0756 to −0.0461) for the human labels; their difference is +0.0009 (−0.0129 to 0.0163). "Exact accuracy falls as N grows" is therefore not an artefact of the instrument.

*The response-curve slope does not.* The reason is that YOLO undercounts crowded images, and the more objects are requested, the more it misses. On the audited subset, at N = 10 the humans count 11.66 objects on average in SD1.5 images while YOLO counts only 8.76; SDXL shows the same pattern, 14.69 against 12.10. Because the high-N counts are cut the most, a response curve drawn from YOLO counts is flattened (a slope of 1 means each extra requested object adds one drawn object): for SD1.5 the slope from human counts is 1.24 (0.89–1.73) but only 0.93 (0.67–1.20) from YOLO, a paired difference of +0.31 (0.03–0.68); for SDXL the human slope, 1.52 (1.16–2.00), is likewise above YOLO's 1.24 (1.00–1.51), a difference of +0.28 (0.06–0.58). So when only YOLO is used, SD1.5 seems to stop adding objects at around eight, but that is an artefact of YOLO's undercounting, not a limit of the model. On the other hand, the human-label interval for SD1.5 includes 1, so we do not claim that it draws more than requested either. Finally, the difference depends on YOLO's confidence threshold: it is clear (the interval excludes zero) at 0.25 and 0.5, but not at 0.15 (Appendix A).

![YOLO versus human labels](figures/human_overlay.png)

*Figure 3. Mean count (left) and exact-count rate (right): YOLO versus human reference labels on the audited subset (SD1.5 and SDXL).*

### 4.1 Auditing the counter on FLUX.1-schnell

On the 100 FLUX.1-schnell labels YOLO counts more accurately than on the SD models (Table 3): YOLO and the humans give the same number on 64% of images (0.54–0.74), against 54% and 58% on the SD models, and YOLO undercounts by 0.54 objects on average (−0.90 to −0.23), less than the 0.87 and 0.86 on the SD models. Because the undercount is milder, YOLO does not flatten the FLUX.1-schnell response curve: the slope is 1.07 (0.87–1.28) from human counts and 0.99 from YOLO, a difference of +0.08 (−0.04 to 0.23) whose interval includes zero. YOLO does, however, miss objects even when few are requested, so its exact rate is 0.10 lower than the humans' (−0.17 to −0.03). By category, YOLO's error is concentrated in a few classes (only 7–14 images each, so descriptive), and each fails differently. For *car*, FLUX.1-schnell draws the right number (human counts match the request on average, 0.00), but YOLO misses cars in crowded scenes and comes out 2.11 below the request. For *banana*, FLUX.1-schnell itself under-draws (1.50 fewer on average), and YOLO, which reads a bunch as one or two fruits, misses another 0.79. For *book*, FLUX.1-schnell actually over-draws (1.64 more on average), but YOLO merges stacked books, so the two errors cancel and YOLO's count lands near the request (+0.07), making the books look right; image by image, YOLO and the humans agree on only 14% of them. In short, on FLUX.1-schnell YOLO is more accurate overall, does not flatten the response curve, and its exact rate falls with N just as the humans' does; but it understates accuracy and miscounts particular objects, so YOLO-based exact rates and object differences on FLUX.1-schnell should be read with caution.

*Table 3. YOLO versus human counts on the 100 audited FLUX.1-schnell images. With 14–15 images per N the per-N rows are descriptive only.*

| N | images | agreement | YOLO exact | human exact | bias [95% CI] |
|---:|---:|---:|---:|---:|---|
| 2 | 15 | 0.67 | 0.60 | 0.87 | −0.40 [−1.07, 0.12] |
| 3 | 15 | 0.73 | 0.47 | 0.60 | −0.33 [−0.73, 0.00] |
| 4 | 14 | 0.50 | 0.50 | 0.43 | −0.57 [−1.40, 0.27] |
| 5 | 14 | 0.79 | 0.21 | 0.29 | +0.14 [−0.15, 0.47] |
| 6 | 14 | 0.57 | 0.07 | 0.36 | −0.43 [−1.54, 0.33] |
| 8 | 14 | 0.64 | 0.21 | 0.29 | −1.71 [−3.62, −0.36] |
| 10 | 14 | 0.57 | 0.21 | 0.14 | −0.50 [−1.50, 0.15] |
| **all** | **100** | **0.64** | **0.33** | **0.43** | **−0.54 [−0.90, −0.23]** |

<p align="center"><img src="figures/flux_judge_bias_by_n.png" width="520" alt="FLUX detector bias by requested count"></p>

*Figure 4. FLUX.1-schnell: detector bias against the human count, by requested count.*

---

## 5. Results

### 5.1 The number is read, but counts are dispersed (RQ1)

First, does the model read the number? If each extra requested object adds one drawn object, the slope of the response curve is 1. On the full main arm the slope from YOLO counts is 0.89 (95% CI 0.70–1.10) on SD1.5 and 1.28 (1.06–1.53) on SDXL; the audit-subset slopes from YOLO and from human counts are given in Section 4. The proposal's hypothesis H1 predicted that models do not read large numbers well: the more objects requested, the more the counts lag, giving a slope well below 1. That is not what we find. At the primary threshold the SD1.5 slope interval includes 1 whether YOLO or human counts are used, and SDXL is even above 1, so H1 is not supported: the models do read the number.

The problem is dispersion. When SD1.5 is asked for 10 objects, YOLO counts 8.71 on average, only 1.3 short, which looks close; but images vary widely (standard deviation 5.2 objects) and only 9% have exactly 10. A close average does not mean each image is close. The "only 1.3 short" also holds only for YOLO on SD1.5: with human counts the SD1.5 mean on the audited subset is actually 11.66, and the SDXL YOLO mean is 12.42, both too many. SDXL beats SD1.5 at low counts (exact rate 0.74 against 0.61 at N = 2) but only barely at high counts (0.12 against 0.09), and when it is wrong it usually draws too many rather than too few. In short, the models read the requested number, and the average count rises with N; accuracy is low not because the number is misread but because the same request yields widely different counts from image to image. The next question is whether that spread comes from the prompt or from the luck of the seed (Section 5.2).

*Table 4. Main arm (YOLO, confidence 0.25). Top block: SD1.5, 16 seeds per prompt. Bottom block: SDXL, 8 seeds. "Reachable" is the fraction of the 10 prompts with at least one exact image in the sampled seeds.*

| N | E[count] | SD | exact rate | reachable | never reachable |
|---:|---:|---:|---:|---:|---:|
| ***SD1.5 (16 seeds)*** | | | | | |
| 2 | 2.18 | 1.01 | 0.61 | 1.00 | 0.00 |
| 3 | 3.11 | 1.28 | 0.38 | 1.00 | 0.00 |
| 4 | 3.82 | 1.84 | 0.30 | 0.90 | 0.10 |
| 5 | 5.23 | 2.63 | 0.24 | 1.00 | 0.00 |
| 6 | 6.28 | 3.59 | 0.16 | 0.90 | 0.10 |
| 8 | 8.49 | 5.23 | 0.09 | 0.80 | 0.20 |
| 10 | 8.71 | 5.20 | 0.09 | 0.80 | 0.20 |
| ***SDXL (8 seeds)*** | | | | | |
| 2 | 2.24 | 1.38 | 0.74 | 1.00 | 0.00 |
| 3 | 3.10 | 1.63 | 0.48 | 0.90 | 0.10 |
| 4 | 4.54 | 3.03 | 0.36 | 1.00 | 0.00 |
| 5 | 5.49 | 3.56 | 0.20 | 0.90 | 0.10 |
| 6 | 7.05 | 6.37 | 0.16 | 0.60 | 0.40 |
| 8 | 9.49 | 5.29 | 0.14 | 0.80 | 0.20 |
| 10 | 12.42 | 6.62 | 0.12 | 0.60 | 0.40 |

![Number-response curve](figures/response_curve.png)

*Figure 5. Number-response curve on the main arm for all three models. Error bars are ±1 SD across images (not confidence intervals). Stars: human-label means on the audited SD1.5/SDXL subset.*

<p align="center"><img src="figures/generated_examples.png" width="640" alt="Example FLUX images: exact, too few, too many"></p>

*Figure 6. Example FLUX.1-schnell images at N = 4, 8 and 10: exact, too few, too many, by the human count printed under each image. Rule: within the 100 labelled FLUX.1-schnell images, the one with the lowest sample id in each cell (`scripts/make_examples_figure.py`).*

### 5.2 Most small-count errors are seed luck (RQ2)

An ICC near 0 means the differences come mostly from the seed (luck); near 1 means they come mostly from the prompt itself. On SD1.5, when few objects are requested (N = 2–5) the ICC is only 0.03–0.25: the same prompt can flip from right to wrong, or wrong to right, just by changing the seed, so the errors are almost all luck. With more objects the ICC rises to 0.33 and 0.32 at N = 6 and N = 8 (0.24 at N = 10), so about a third of the differences lie between prompts: some prompts are simply harder to draw correctly. On SDXL the point estimates range from −0.07 to 0.23, but every interval includes zero (each prompt has only 8 seeds, so the estimates are imprecise), so we do not say whether its errors come mainly from the seed or the prompt. Another view is the stable wrong answer: if at least half of a prompt's images show the same wrong count, the prompt keeps failing in the same way. This is uncommon, holding for only 4.3% of SD1.5 and 12.9% of SDXL prompts. In short, small-count errors are mostly luck and resampling has a good chance of fixing them; at larger counts the prompt matters more, some prompts keep failing, and resampling alone may not help (Section 5.3).

![Within-count ICC](figures/icc_by_n.png)

*Figure 7. Within-count ICC by requested count with 95% prompt-cluster bootstrap intervals, for all three models.*

### 5.3 Resampling works, up to a price (RQ3)

91.4% (95% CI 82.5–96.0) of SD1.5 prompts are drawn correctly at least once in 16 seeds, and 82.9% (72.4–89.9) of SDXL prompts in 8 seeds, so most prompts can reach a correct image if we simply try a few more times. The two models have different numbers of seeds, so a fair comparison uses the same 8 seeds: with the first 8 seeds both models reach 82.9%, and averaging over every possible set of 8 SD1.5 seeds gives 78.3% (71.2–84.8), about the same. The larger the count, however, the more prompts never succeed: at N = 8 and N = 10, 20% of SD1.5 prompts have no correct image in 16 tries, and at N = 6 and N = 10, 40% of SDXL prompts have none in 8.

To check that this is not a fluke, we used the last eight SD1.5 seeds, which the analysis had not touched, and asked whether each prompt is correct at least once in those 8 tries (held-out success@8). The result agrees with the above: every prompt succeeds at N = 2–3 (1.00), 0.80 at N = 4–5, 0.60 at N = 6, dropping to 0.40 (0.10–0.70) at N = 8 and 0.50 (0.20–0.80) at N = 10. The cost of resampling also rises with the count. On average, the number of images needed for one correct image (= 1/exact rate) on SD1.5 is only 1.6 at N = 2, 4.1 at N = 5 and 11.4 at N = 10; on SDXL it runs from 1.4 to 8.0. A prompt that never succeeded is not proven impossible; we can only say its chance per try is low: at most about 17.1% after 16 failures and 31.2% after 8.

In short, resampling works very well for small counts, usually giving a correct image within a few tries; as the count grows it takes more images, and some prompts never succeed within our budget, so resampling alone is no longer worth it.

![Success at k](figures/success_at_k.png)

*Figure 8. In-sample success@k (left; SD1.5 16 seeds, SDXL and FLUX.1-schnell 8) and held-out success@k on the untouched last eight SD1.5 seeds (right).*

![Cost of remedies](figures/cost_of_remedies.png)

*Figure 9. Images per exact image for retrying and for the tested prompt-side alternatives.*

### 5.4 A newer architecture: FLUX.1-schnell (RQ1–RQ3)

To compare fairly at the same budget, every model in this section uses only the first 8 seeds of each prompt (the first 8 of SD1.5's 16), so the SD1.5 numbers differ slightly from the sections above. Of the three models, FLUX.1-schnell reads the number in the prompt best. Its YOLO slope is 0.97 (0.85–1.09) and its human-label slope is 1.07 (0.87–1.28); both intervals include 1, meaning that each extra object requested adds about one object to the image on average, and the YOLO interval is the narrowest of the three, so the estimate is the most stable. Its counts are also less spread out: at N = 10 the standard deviation of the count error is only 3.1, about half that of SD1.5 (5.4) and SDXL (6.6). As a result its exact rate is higher: under YOLO it is the highest of the three models at every N, and under the human labels it is the highest overall (Table 5). Even so, at N ≥ 6 its exact rate is still only 0.14–0.36. In short, a newer architecture does make the model better at drawing the right number, but it still often fails at larger counts: counting is improved, not solved.

*Table 5. Exact-count rate by model. Left: YOLO on the full main arm, first 8 seeds per prompt. Right: human labels (FLUX.1-schnell 14–15 images per N, SD models 28–29), so the right block is descriptive.*

| N | YOLO: FLUX | YOLO: SD1.5 | YOLO: SDXL | human: FLUX | human: SD1.5 | human: SDXL |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | **0.76** | 0.60 | 0.74 | **0.87** | 0.71 | 0.75 |
| 3 | **0.55** | 0.31 | 0.48 | **0.60** | 0.21 | 0.21 |
| 4 | **0.47** | 0.34 | 0.36 | 0.43 | 0.32 | 0.50 |
| 5 | **0.39** | 0.26 | 0.20 | **0.29** | 0.21 | 0.21 |
| 6 | **0.25** | 0.19 | 0.16 | **0.36** | 0.34 | 0.17 |
| 8 | **0.20** | 0.14 | 0.14 | **0.29** | 0.14 | 0.10 |
| 10 | **0.24** | 0.10 | 0.12 | 0.14 | 0.00 | 0.14 |
| **all** | **0.41** | 0.28 | 0.31 | **0.43** | 0.28 | 0.30 |

**Where the error comes from.** Next we ask where FLUX.1-schnell's errors come from. Its within-count ICC is 0.36, 0.65, 0.45, 0.23, 0.27, 0.38 and 0.23 for N = 2, …, 10, every interval for N ≥ 3 excludes zero (e.g. 0.65 [0.08, 0.75] at N = 3, 0.38 [0.17, 0.49] at N = 8), and all are higher than on either SD model. In other words, FLUX.1-schnell's results depend more on the prompt itself than the SD models' do, and are not just seed luck. To see which part of the prompt matters, we split the count error (count minus N), in order, into four sources: the requested count N, the object category, the combination of N and object, and what is left over, which we attribute to the seed (residual). This split is only descriptive; the result is:

*Table 6. Error-variance shares at 8 seeds per prompt (YOLO; no intervals).*

| Model | N | object | N × object | seed |
|---|---:|---:|---:|---:|
| FLUX.1-schnell | 1.1% | 16.8% | 20.1% | 62.0% |
| SD1.5 | 3.0% | 15.8% | 14.4% | 66.8% |
| SDXL | 2.9% | 6.9% | 12.4% | 77.8% |

On FLUX.1-schnell seed luck is still the largest source (62.0%), but the object-related part (object plus N × object, 37% in total) is much larger than on SDXL (19%). In addition, 21.4% of FLUX.1-schnell prompts consistently land on the same wrong count (4.3% on SD1.5, 12.9% on SDXL), so the same prompt more often gives the same wrong answer. These numbers are all YOLO-based, however, and must be discounted. Section 4.1 shows that YOLO's error on FLUX.1-schnell depends on the object: at N = 8 it most often counts 0 cars, and at N = 3 it most often counts one banana or one book, while the human labels show that FLUX.1-schnell actually draws the right number of cars and too many books. So part of the object effect in the table comes from YOLO miscounting, not from FLUX.1-schnell misdrawing. Part of it is real: the labels also show FLUX.1-schnell drawing too few bananas and too many books and apples. In short, FLUX.1-schnell's errors depend more on the prompt than the SD models' do, and part of this is confirmed by the human labels; how large the object effect really is can only be settled by labelling many images of the same prompt, which we leave to future work.

**Resampling.** 92.9% (84.3–96.9) of FLUX.1-schnell prompts succeed at least once in 8 seeds, against 82.9% for both SD models at the same budget; at N = 10 every FLUX.1-schnell prompt is reachable (60% for SD1.5 and SDXL). Images per success run from 1.3 at N = 2 to 5.0 at N = 8 and 4.2 at N = 10. Two of the five never-reached prompts (banana and book at N = 3) have a YOLO mode of 1, the detector failure described above, so true reachability may be higher. In short, on FLUX.1-schnell retrying is still the right first move and is cheaper.

---

## 6. Prompt Rewording

Prompt-side changes were tested only at N ∈ {4, 8}: SD1.5 ran the phrasing, scene and layout arms and FLUX.1-schnell the phrasing arm only, both with YOLO counts only (the human labels cover the main arm only), so a change in the YOLO count cannot be separated from a change in the generator's count. Of the 21 exploratory contrasts on SD1.5, none meets the joint-effectiveness rule at confidence 0.25. Explicit "exactly N" phrasing raises the count (pooled +1.40, 95% CI +0.49 to +2.42) and a cluttered scene lowers it (−1.37, −2.47 to −0.43), but neither moves the exact rate detectably (pooled −0.003 and −0.003). No tested level has a positive exact-rate contrast whose interval excludes zero; the only two that exclude zero are negative (casual at N = 4, −0.100; single row at N = 8, −0.081). Casual phrasing meets the joint-effectiveness rule only at confidence 0.15, so it is not robust. The full table is in Appendix B.

Against retrying, the 2× rule keeps retry in both tested SD1.5 cells: at N = 4 the best alternative (cluttered scene) has exact rate 0.31 against 0.30 (1.04×); at N = 8 word phrasing reaches 0.125 against 0.094 (1.33×). The alternatives are slightly cheaper in images per success, but the gain is far below 2×.

On FLUX.1-schnell the phrasing arm gives the same answer as on SD1.5: none of the 12 contrasts (each of the 4 templates pooled over N, at N = 4 and at N = 8) meets the joint-effectiveness rule, and every exact-rate interval includes zero (pooled differences from −0.038 to +0.019). What differs is that wording hardly moves the FLUX.1-schnell count: "exactly N" adds 1.40 objects on SD1.5 but only 0.01 on FLUX.1-schnell (−0.41 to +0.44), and all four templates stay within 0.2 objects when pooled. In other words, the different wordings give almost the same result on FLUX.1-schnell; rewording neither helps nor hurts. Against retrying, the 2× rule keeps retry in both cells: the best alternative is word phrasing at N = 4 (0.46 against 0.47, 0.97×) and casual phrasing at N = 8 (0.28 against 0.20, 1.38×). In short, on both architectures rewording the prompt is no substitute for retrying.

![Exact rate by phrasing template](figures/interventions_exact_rate.png)

*Figure 10. Exact-count accuracy by phrasing template. Remedies were run at N = 4 and 8 only (SD1.5 and FLUX.1-schnell); the SDXL panel shows the reference curve.*

---

## 7. Practical Guidelines

1. **Retry first.** At small N retrying is cheap: 1.6 images per exact image at N = 2 on SD1.5 (1.4 on SDXL, 1.3 on FLUX.1-schnell), 3.3 at N = 4, but 10.7 at N = 8 and 11.4 at N = 10 (4.2 on FLUX.1-schnell).
2. **Set a stopping point.** If a prompt has no exact image in 16 tries, its per-seed success probability is at most about 17.1% (95% upper bound; 31.2% after 0/8). Stop retrying and change something. This is an operational heuristic, not proof of impossibility.
3. **Do not rely on rewording.** It shifts the count but did not raise exact-count accuracy in any test.

Table 7 gives the retry cost per cell.

*Table 7. Retry cost and the 2× rule (images per success = 1/exact rate, a marginal quantity). "Keep retry" means the best alternative does not reach twice the retry success rate, so we recommend retrying; the bracket gives the alternative's success rate as a multiple of retry's. Omitted for space: SDXL N = 3 and 5 (2.1 and 5.0 images per success) and FLUX.1-schnell N = 3 and 5 (1.8 and 2.6).*

| Model | N | retry exact | retry img/succ. | best alternative | alt. img/succ. | recommendation |
|---|---:|---:|---:|---|---:|---|
| SD1.5 | 2 | 0.61 | 1.6 | not tested | – | retry |
| SD1.5 | 3 | 0.38 | 2.6 | not tested | – | retry |
| SD1.5 | 4 | 0.30 | 3.3 | cluttered scene | 3.2 | keep retry (1.04×) |
| SD1.5 | 5 | 0.24 | 4.1 | not tested | – | retry |
| SD1.5 | 6 | 0.16 | 6.2 | not tested | – | retry |
| SD1.5 | 8 | 0.09 | 10.7 | word phrasing | 8.0 | keep retry (1.33×) |
| SD1.5 | 10 | 0.09 | 11.4 | not tested | – | retry |
| SDXL | 2 | 0.74 | 1.4 | not tested | – | retry |
| SDXL | 4 | 0.36 | 2.8 | not tested | – | retry |
| SDXL | 6 | 0.16 | 6.2 | not tested | – | retry |
| SDXL | 8 | 0.14 | 7.3 | not tested | – | retry |
| SDXL | 10 | 0.12 | 8.0 | not tested | – | retry |
| FLUX.1-schnell | 2 | 0.76 | 1.3 | not tested | – | retry |
| FLUX.1-schnell | 4 | 0.47 | 2.1 | word phrasing | 2.2 | keep retry (0.97×) |
| FLUX.1-schnell | 6 | 0.25 | 4.0 | not tested | – | retry |
| FLUX.1-schnell | 8 | 0.20 | 5.0 | casual phrasing | 3.6 | keep retry (1.38×) |
| FLUX.1-schnell | 10 | 0.24 | 4.2 | not tested | – | retry |

---

## 8. Discussion and Limitations

Two results surprised us. The first concerns RQ1: the proposal predicted that the drawn count would fall further and further behind the requested count and eventually level off (saturate), but on SD1.5 at the primary detector threshold we do not see this. The real problem is spread: at N = 10 the YOLO mean is 8.71, not far from 10, yet only 9% of SD1.5 images are exact, because many images have too many objects and many too few, and they average out close to the target. The second surprise is that the results depend on the counting tool: YOLO misses 0.11 objects at N = 2 but 2.74 at N = 10, so the more objects there are, the more it misses. The trend that larger counts are harder to get right is therefore unaffected, but the slope of the response curve changes with the counter and cannot be fully trusted.

Since the model can draw the right count, just not every time, the practical question for users is not only "can the model count" but "how many images do I need to generate to get one with the right count". Most prompts succeed after a few tries, but some never do within our budget: 20% of SD1.5 prompts at N ≥ 8 and 40% of SDXL prompts at N = 6 and 10. For these prompts, retrying without limit is not worth it and a different wording might be worth trying, but none of the rewordings we tested on SD1.5 or FLUX.1-schnell reliably helped, so this remains an open problem.

The FLUX.1-schnell extension shows that these conclusions largely carry over to a newer architecture, to a different degree. FLUX.1-schnell, with its stronger T5 text encoder, draws a mean count closest to the requested one, its spread is halved and its exact rate is higher, yet it still often fails at large N. Its errors are still mostly seed luck and retrying takes fewer images, so "retry first" is even better supported on FLUX.1-schnell, where rewording did not help either. FLUX.1-schnell also gives more consistent answers for the same prompt, but part of this comes from YOLO, which consistently miscounts bunched bananas, stacked books and crowded cars. This also reminds us that each new generator can make the counter fail in new ways, so the counter must be audited against human labels again for every new model.

Limitations, stated once:

- The human labels have two independent counts that differ little (quadratic-weighted κ 0.95), though more often at large N (72% exact on SD at N = 10). The labels cover the main arm only and cannot validate RQ4, ICC, reachability or success@k.
- Three open models, ten COCO categories, one laptop GPU plus a free Kaggle T4; numbers are within-run contrasts and not comparable to published tables.
- FLUX.1-schnell was added after the final talk: main and phrasing arms only, 4-bit NF4, a 2024 open model rather than a state-of-the-art commercial one, and only 100 human labels (14–15 per N). Its ICC, stable-wrong share and object effect are YOLO-based and partly reflect detector error.
- Interventions: N ∈ {4, 8} only; three arms on SD1.5, the phrasing arm on FLUX.1-schnell, none on SDXL; YOLO counts only; exploratory.
- When there are many objects, even humans may not count them exactly, so at large N we trust only whether YOLO counts too many or too few, not the exact size of its bias.
- The response-curve bias is threshold-dependent: the human-minus-detector slope difference excludes zero at confidence 0.25 and 0.5 but not 0.15. It also rests partly on a few umbrella images that the annotators counted as dozens of umbrellas (up to 63, against 15 for YOLO). Without the umbrella category (186 images per model) the difference at confidence 0.25 shrinks to +0.17 [−0.03, 0.40] on SD1.5 and +0.15 [−0.00, 0.32] on SDXL and no longer excludes zero; it stays positive at every threshold and still excludes zero at 0.5.
- We did not train or fine-tune any model and did not look inside the models; we only see the prompt that goes in and the image that comes out, so we can say whether a model drew the right count but not why it got it wrong.

---

## 9. Conclusion

Prompt or dice roll? At small counts (N ≤ 5) it is mostly the dice: within-count ICC is at most 0.25 and retrying is cheap. At N = 6–8 about a third of the variance is between prompts, and at N ≥ 8 a fifth of SD1.5 prompts never produced an exact image in 16 seeds, so part of the failure belongs to the prompt. The practical rule is to retry while the per-image success rate makes the spend worthwhile, to stop after 0/16 (per-seed success at most about 17%), and not to expect rewording to raise exact-count accuracy. A newer model, FLUX.1-schnell, counts better and makes retrying cheaper, but the seed still decides most of the outcome.

---

## 10. Team Contributions

The following breakdown was discussed and agreed on by all team members. Percentages sum to 100%.

| Member | Share | What this person worked on |
|---|---:|---|
| 陳奕嘉 | 25% | Study design; proposal presentation; programming of the test pipeline; SD1.5 and SDXL image generation; final presentation. |
| 謝承軒 | 25% | Study design; proposal presentation; SD1.5 and SDXL image generation; final presentation. |
| 王品媛 | 25% | Study design; proposal presentation; FLUX.1-schnell image generation; human image labelling; final presentation; final report. |
| 黃羿慈 | 25% | Study design; proposal presentation; human image labelling; data analysis and interpretation of results; final presentation; final report. |
| **Total** | **100%** | |

---

## References

1. Black Forest Labs. FLUX.1. Model release, <https://github.com/black-forest-labs/flux>, 2024. FLUX.1-schnell checkpoint: `black-forest-labs/FLUX.1-schnell`, Apache-2.0.
2. C. J. Clopper and E. S. Pearson. The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4):404–413, 1934.
3. Jacob Cohen. A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1):37–46, 1960.
4. Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. QLoRA: Efficient finetuning of quantized LLMs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.
5. Xuyang Guo, Jiayan Huo, Yingyu Liang, Zhenmei Shi, Zhao Song, Jiahao Zhang, and Zhen Zhuang. Text-to-image diffusion models cannot count, and prompt refinement cannot help. arXiv preprint arXiv:2503.06884, 2025. Introduces T2ICountBench (v1 March 2025, v2 January 2026).
6. Glenn Jocher and Jing Qiu. Ultralytics YOLO11. Software, version 11.0.0, <https://github.com/ultralytics/ultralytics>, 2024. AGPL-3.0 license.
7. Amita Kamath, Kai-Wei Chang, Ranjay Krishna, Luke Zettlemoyer, Yushi Hu, and Marjan Ghazvininejad. GenEval 2: Addressing benchmark drift in text-to-image evaluation. arXiv preprint arXiv:2512.16853, 2025.
8. Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C. Lawrence Zitnick. Microsoft COCO: Common objects in context. In *European Conference on Computer Vision (ECCV)*, pages 740–755, 2014.
9. Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. SDXL: Improving latent diffusion models for high-resolution image synthesis. In *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2307.01952.
10. Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21(140):1–67, 2020.
11. Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 10684–10695, 2022.
12. Patrick E. Shrout and Joseph L. Fleiss. Intraclass correlations: Uses in assessing rater reliability. *Psychological Bulletin*, 86(2):420–428, 1979.
13. Sandeep Wadhwa, Mayank Vatsa, Richa Singh, Parrva Chirag Shah, and Prakhar Galriya. NumBench: Diagnosing counting failures in text-to-image models. arXiv preprint arXiv:2608.28206, 2026.

---

## Appendix A. Threshold Sensitivity

The primary threshold is 0.25; 0.15 and 0.5 are sensitivity checks. Directions persist at all three: slopes are positive and exact accuracy falls with N under both instruments. Magnitudes are threshold-dependent.

*Table A1. Full-bank YOLO response slopes, and the human-label minus detector slope difference on the audited subset, by YOLO confidence threshold.*

| conf | SD1.5 slope | SDXL slope | SD1.5 label − det. | SDXL label − det. |
|---:|---|---|---|---|
| 0.15 | 1.02 [0.81, 1.25] | 1.42 [1.16, 1.70] | +0.17 [−0.07, 0.43] | +0.16 [−0.01, 0.37] |
| 0.25 | 0.89 [0.70, 1.10] | 1.28 [1.06, 1.53] | +0.31 [0.03, 0.68] | +0.28 [0.06, 0.58] |
| 0.50 | 0.70 [0.54, 0.87] | 1.07 [0.89, 1.27] | +0.49 [0.14, 0.99] | +0.50 [0.16, 0.96] |

The SD1.5 slope is compatible with 1 at 0.15 and 0.25 but below 1 at 0.5, so that statement applies to the primary threshold. SD1.5 reachability at k = 16 is 0.83 at confidence 0.15, 0.91 at 0.25 and 0.89 at 0.5.

## Appendix B. Full Intervention Table

All 21 contrasts against the reference cell (SD1.5, YOLO 0.25). None meets the joint-effectiveness rule (both the exact-rate and the count intervals exclude zero).

*Table B1. Paired contrasts against the reference cell. Exploratory, no multiplicity correction. The realistic-scene rows exclude the car cell (nine categories per N).*

| Family | Level | N | exact Δ [95% CI] | count Δ [95% CI] |
|---|---|---|---|---|
| phrasing | word | pooled | +0.003 [−0.069, +0.072] | −0.07 [−0.66, +0.49] |
| phrasing | word | 4 | −0.025 [−0.138, +0.081] | +0.38 [−0.39, +1.12] |
| phrasing | word | 8 | +0.031 [−0.056, +0.113] | −0.51 [−1.35, +0.22] |
| phrasing | explicit | pooled | −0.003 [−0.062, +0.059] | +1.40 [+0.49, +2.42] |
| phrasing | explicit | 4 | −0.013 [−0.062, +0.037] | +1.02 [+0.42, +1.82] |
| phrasing | explicit | 8 | +0.006 [−0.100, +0.113] | +1.77 [+0.02, +3.67] |
| phrasing | collection | pooled | −0.028 [−0.069, +0.013] | −0.17 [−0.74, +0.35] |
| phrasing | collection | 4 | −0.013 [−0.069, +0.050] | +0.02 [−0.51, +0.52] |
| phrasing | collection | 8 | −0.044 [−0.094, +0.000] | −0.35 [−1.34, +0.51] |
| phrasing | casual | pooled | −0.053 [−0.103, +0.000] | +0.82 [+0.07, +1.60] |
| phrasing | casual | 4 | −0.100 [−0.169, −0.025] | +0.68 [−0.05, +1.46] |
| phrasing | casual | 8 | −0.006 [−0.062, +0.056] | +0.95 [−0.38, +2.24] |
| scene | cluttered | pooled | −0.003 [−0.075, +0.078] | −1.37 [−2.47, −0.43] |
| scene | cluttered | 4 | +0.013 [−0.106, +0.138] | −0.09 [−0.70, +0.39] |
| scene | cluttered | 8 | −0.019 [−0.094, +0.075] | −2.64 [−4.52, −1.14] |
| scene | realistic | pooled | −0.024 [−0.104, +0.056] | −1.29 [−2.95, +0.05] |
| scene | realistic | 4 | −0.062 [−0.167, +0.062] | +0.06 [−0.78, +1.01] |
| scene | realistic | 8 | +0.014 [−0.097, +0.125] | −2.65 [−5.70, −0.26] |
| layout | row | pooled | −0.053 [−0.112, +0.016] | +0.94 [−0.18, +2.01] |
| layout | row | 4 | −0.025 [−0.119, +0.087] | +1.89 [+0.43, +3.61] |
| layout | row | 8 | −0.081 [−0.150, −0.025] | −0.01 [−1.29, +1.02] |

The 12 phrasing contrasts on FLUX.1-schnell (YOLO 0.25; the reference is the same cell of the FLUX.1-schnell main arm, 8 seeds per prompt) likewise include none that meets the joint-effectiveness rule.

*Table B2. FLUX.1-schnell phrasing arm: paired contrasts against the reference cell. Exploratory, no multiplicity correction.*

| Phrasing | N | exact Δ [95% CI] | count Δ [95% CI] |
|---|---|---|---|
| word | pooled | +0.019 [−0.088, +0.144] | −0.06 [−0.64, +0.39] |
| word | 4 | −0.013 [−0.125, +0.100] | −0.01 [−0.43, +0.41] |
| word | 8 | +0.050 [−0.125, +0.275] | −0.10 [−1.09, +0.65] |
| explicit | pooled | −0.038 [−0.106, +0.025] | +0.01 [−0.41, +0.44] |
| explicit | 4 | −0.050 [−0.125, +0.025] | −0.05 [−0.39, +0.31] |
| explicit | 8 | −0.025 [−0.138, +0.075] | +0.08 [−0.73, +0.85] |
| collection | pooled | −0.025 [−0.131, +0.069] | −0.17 [−0.61, +0.34] |
| collection | 4 | −0.100 [−0.263, +0.050] | −0.18 [−0.61, +0.30] |
| collection | 8 | +0.050 [−0.063, +0.163] | −0.16 [−0.91, +0.75] |
| casual | pooled | −0.013 [−0.125, +0.106] | −0.12 [−0.49, +0.21] |
| casual | 4 | −0.100 [−0.238, +0.063] | −0.04 [−0.36, +0.26] |
| casual | 8 | +0.075 [−0.075, +0.225] | −0.20 [−0.85, +0.39] |

## Appendix C. Deviations from the Proposal

- The human labels have two independent counts and κ meets the proposal's criterion, but there is no documented adjudication and no error-type labels; the audit uses the first count.
- The car realistic-scene cell was excluded after the run, because its prompt asks for other cars in the background.
- FLUX.1-schnell was not in the proposal; it was added after the final talk at the TA's suggestion, on the main and phrasing arms only, in 4-bit NF4, with its own 100-label audit kept separate from the 400.

## Appendix D. Reproducibility

Seeds are a CRC32 of the prompt id, so the image bank is exactly reproducible. The 4,000 PNGs and the model weights are not versioned; manifests, counts, labels, JSON/CSV artifacts and figures are. Generation took 3.64 s per SD1.5 image (136 min) and 11.63 s per SDXL image (109 min); one YOLO11x pass over all images took about 25 min on CPU, and every analysis runs in under 10 s. FLUX.1-schnell was generated and counted on Kaggle (`notebooks/kaggle_flux.ipynb` for the main arm, `notebooks/kaggle_flux_phrasing.ipynb` for the phrasing arm; about 22–24 s per image on one T4); the tables comparing FLUX.1-schnell with the two SD models are produced by `scripts/flux_summary.py`, and the FLUX.1-schnell counter audit is computed by `countprobe.audit` from the 100 human labels (`labels_flux.csv`).

Code, manifests, counts, labels and figures are at <https://github.com/chen1plus/ml-final>. The SD1.5/SDXL study and all analyses ran in a Python 3.11 environment pinned in `requirements.txt`: PyTorch 2.15.0, diffusers 0.43.0, transformers 5.25.0, accelerate 1.16.0, ultralytics 8.4.225, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1, statsmodels 0.15.0 and Matplotlib 3.11.2. The FLUX.1-schnell notebook installed the then-current releases on Kaggle (`diffusers>=0.32`, `transformers>=4.46`, accelerate, bitsandbytes, ultralytics) in December 2026; these versions were not pinned, so regenerated FLUX.1-schnell images may differ slightly, while every analysis is exactly reproducible from the versioned counts and labels.

### D.1 Re-running the analyses only (no GPU, minutes)

Every number in this report can be recomputed from the versioned counts and labels:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source scripts/_env.sh                    # puts .venv/bin on PATH and keeps caches inside the repo

python -m countprobe.analyze_reliability --run results/study --conf 0.25 --labels results/labels/labels_human.csv
python -m countprobe.analyze_interventions --run results/study --conf 0.25
python -m countprobe.audit --labels results/labels/labels_human.csv \
    --judge results/study/yolo_sd15.jsonl,results/study/yolo_sdxl.jsonl \
    --conf 0.25 --out results/study/audit
python scripts/threshold_sensitivity.py --run results/study \
    --labels results/labels/labels_human.csv --out results/study/threshold_sensitivity.json
python scripts/compare_annotators.py      # human vs AI labels -> results/study/audit/human_vs_ai.json
python scripts/inter_annotator.py         # two human annotators -> results/study/audit/inter_annotator.json

# FLUX.1-schnell audit and three-model tables
python -m countprobe.audit --labels results/labels/labels_flux.csv \
    --judge results/study/yolo_flux.jsonl --conf 0.25 --out results/study/audit_flux
python -m scripts.flux_summary --run results/study --labels results/labels/labels_flux.csv \
    --out results/study/flux

python -m scripts.fill_report --run results/study --report docs/final_report.md   # copy figures, check links
python -m unittest discover -s tests -p 'test_*.py'
```

On Windows, run the Python commands with `PYTHONUTF8=1`.

### D.2 Regenerating the image bank (GPU)

```bash
python scripts/download_models.py         # SD1.5 + SDXL weights into .cache/
bash scripts/run_study.sh                 # generate -> count -> analyse (about 4 h on an 8 GB GPU)
```

FLUX.1-schnell needs a GPU with about 16 GB of memory even in 4-bit with CPU offload, so it does not run on the 8 GB GPU used for SD1.5/SDXL; we ran it on Kaggle's free T4, and the notebook (which clones this repository and calls `countprobe.generate` and `countprobe.judges`) is the way to reproduce it without a large GPU. Open `notebooks/kaggle_flux.ipynb` on Kaggle with a T4 GPU and internet on, and add a Hugging Face `HF_TOKEN` under Secrets (the model is gated: accept its license on the model page first). Put the notebook outputs `manifest_flux.jsonl`, `yolo_flux.jsonl` and `run_flux.json` into `results/study/` and the images into `results/study/images/flux/`. On a local GPU with 16 GB or more the same run is:

```bash
python -m countprobe.generate --model flux --design main --seeds 8 --quantize nf4 --out results/study
python -m countprobe.judges --manifest results/study/manifest_flux.jsonl \
    --out results/study/yolo_flux.jsonl --weights yolo11x.pt
cat results/study/yolo_sd15.jsonl results/study/yolo_sdxl.jsonl results/study/yolo_flux.jsonl \
    > results/study/yolo_counts.jsonl
```

`scripts/run_study.sh` folds FLUX.1-schnell into the counts and runs its audit and summary when `yolo_flux.jsonl` and `labels_flux.csv` exist; the 400-image audit always uses the SD1.5 and SDXL counts only.

### D.3 Human labels

```bash
# blind sheets (image id and category only, no N)
python scripts/make_blind_sheets.py --sample results/labels/sample.csv \
    --images results/study/images --out results/labels/sheets

# join raw counts back to the sample map
python -m scripts.assemble_labels \
    --raw results/labels/raw_H.csv --sample results/labels/sample.csv \
    --annotator H --out results/labels/labels_human.csv      # human reference labels
python -m scripts.assemble_labels \
    --raw results/labels/raw_A.csv --sample results/labels/sample_sd15.csv \
    --raw results/labels/raw_B.csv --sample results/labels/sample_sdxl.csv \
    --annotator A --out results/labels/labels.csv            # earlier AI labels (comparison only)

# FLUX.1-schnell: 100 blind labels (8 images seen un-blinded were excluded before sampling)
python scripts/make_label_sample.py --run results/study --model flux --total 100 \
    --out results/labels/sample_flux.csv
python -m countprobe.label_tool --sample results/labels/sample_flux.csv \
    --out results/labels/sheet_flux.html
python -m scripts.assemble_labels --raw results/labels/raw_flux.csv \
    --sample results/labels/sample_flux.csv --annotator H --out results/labels/labels_flux.csv

# second human annotator (H2), same blind sheets
python -m scripts.assemble_labels --raw results/labels/raw_H2_sd.csv \
    --sample results/labels/sample.csv --out results/labels/labels_human2.csv
python -m scripts.assemble_labels --raw results/labels/raw_H2_flux.csv \
    --sample results/labels/sample_flux.csv --out results/labels/labels_flux2.csv
```

## Appendix E. Where each number comes from

| Artifact | Written by | Used in |
|---|---|---|
| `results/study/manifest_sd15.jsonl`, `manifest_sdxl.jsonl`, `manifest_flux.jsonl` | `countprobe.generate` | every analysis |
| `results/study/yolo_counts.jsonl` (and `yolo_sd15.jsonl`, `yolo_sdxl.jsonl`, `yolo_flux.jsonl`) | `countprobe.judges` | reliability, audit, interventions |
| `results/study/run_flux.json` | `countprobe.generate` | Section 3.2 (FLUX settings and quantisation) |
| `results/labels/labels_human.csv` (from `raw_H.csv`) | `scripts.assemble_labels` | Section 4, Figure 3, Appendix A |
| `results/labels/labels_flux.csv` (from `raw_flux.csv` and `sample_flux.csv`) | `scripts.assemble_labels` | Sections 4.1 and 5.4 |
| `results/labels/labels_human2.csv`, `labels_flux2.csv` (second annotator, from `raw_H2_sd.csv`, `raw_H2_flux.csv`) | `scripts.assemble_labels` | `scripts/inter_annotator.py` only |
| `results/study/audit/inter_annotator.json` | `scripts/inter_annotator.py` | Section 3.3 |
| `results/labels/labels.csv` (earlier AI labels) | `scripts.assemble_labels` | `scripts/compare_annotators.py` only |
| `results/study/audit/human_vs_ai.json` | `scripts/compare_annotators.py` | Section 3.3 |
| `results/study/reliability/{reliability.json, reliability_summary.csv, heldout_success.csv, reachability_matched.csv, icc_by_n.csv}` | `countprobe.analyze_reliability` | Sections 5.1–5.3 |
| `results/study/audit/{audit.json, audit_by_n.csv, response_curve_by_n.csv, audit_by_category.csv}` | `countprobe.audit` | Section 4 |
| `results/study/audit_flux/{audit.json, audit_by_n.csv, response_curve_by_n.csv, audit_by_category.csv}` | `countprobe.audit` | Section 4.1 |
| `results/study/flux/{flux_summary.json, by_n_k8.csv, variance_k8.csv, labelled_by_model.csv, labelled_by_n.csv, flux_by_category.csv, flux_stubborn_prompts.csv}` | `scripts.flux_summary` | Section 5.4 |
| `results/study/interventions/{interventions.json, interventions_by_arm.csv, decision_rule.md}` | `countprobe.analyze_interventions` | Sections 6 and 7 |
| `results/study/threshold_sensitivity.json` | `scripts/threshold_sensitivity.py` | Appendix A |

The figures in `docs/figures/` are copies of the figures the analyses write to `results/study/` (plus `apples_motivation.png`, the SD1.5 image `apple_n8_numeral_plain_s3015801` from the image bank, and `generated_examples.png`, built by `scripts/make_examples_figure.py`).

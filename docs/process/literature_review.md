# Literature Review — Object-Count Control in Text-to-Image Models

Last updated: 2026-10-24

Scope: what is already known about (i) how badly T2I models fail at exact object counts,
(ii) why they fail, (iii) what fixes exist, and (iv) which measurement gaps remain.
This file motivates the proposal in `docs/process/proposal.md`.

---

## 1. The failure is real, large, and still unsolved

### GenEval (Ghosh et al., NeurIPS 2023 D&B)
- 553 templated prompts; counting subset uses counts **2–4** only, judged by an
  object detector (Mask2Former/COCO).
- Became the de-facto counting/composition metric for SDXL, SD3, FLUX, Qwen-Image, etc.
- **It is now saturated and drifted**: GenEval 2 (below) re-annotated 8 models with
  >23,000 human judgments and found automatic GenEval scores can be off by
  **up to 17.7 percentage points** for recent models. Gemini 2.5 Flash Image scores
  **96.7%** by human judgment on GenEval.
- Implication for us: *any* counting claim based on a single detector + small counts is
  suspect. Measurement must be part of the investigation, not a black box.

### GenEval 2 (Kamath et al., arXiv:2512.16853, Dec 2025)
- Expands to 40 objects, 18 attributes, 9 relations, counts **2–7**, variable atomicity.
- Human-judged per-skill results: object generation and color are near-solved, but
  **counting remains the weakest skill**. Counting scores (human-judged, Table 5):
  Gemini 2.5 Flash Image **70.1%**, Qwen-Image **70.3%**, FLUX **55.6%**,
  SD3.5-large **52.2%**, SD3 **49.9%**, SDXL **28.7%**, SD2.1 **22.3%**.
  The paper's Soft-TIFA analysis puts Gemini's counting skill at 69.2%.
- Top model reaches only **35.8%** prompt-level accuracy on the full compositional set.
- Implication: the "counting problem" did not disappear with better models; it moved
  from counts 2–4 in isolation to counts embedded in realistic prompts.

### T2ICountBench (Guo et al., arXiv:2503.06884, v2 Jan 2026)
- 15 models (open + commercial), counts **1–15**, 525 prompts/model, 6 object categories,
  3 scenes, 3 styles; **full human evaluation** (5 annotators; Fleiss κ = 0.58).
- Protocol is lenient: success if **at least 1 of 4** samples has the exact count.
- Results: **no model exceeds 50%** average; best Imagen-3 **43%**, Gemini 2.0 Flash
  **39%**, FLUX 1.1 **35%**, SD3.5 **26%**, Recraft V3 **25%**.
- Difficulty levels: counts 1–5 → 60–80%; 6–10 → **10–30%**; 11–15 → **<10%**.
- Prompt refinement (decomposition, explicit counting instructions) **does not help**.
- Implication: the decay with N is steep and robust across model families; naive prompt
  engineering is not a fix.

### NumBench (Wadhwa et al., arXiv:2608.28206, Aug 2026)
- 640,000 prompts, 1,600 categories, counts **1–100**, factorial design over
  composition (1 vs 2 categories), layout (free-form vs grid/scene/random guidance),
  and appearance.
- Evaluates 5 commercial systems (OpenAI, Gemini, Sora, Midjourney, Grok), 2 open models
  (SDXL, FLUX.2 dev), and 2 specialized counting methods (CountGen, Bounded Attention)
  with a calibrated 3-detector metric (cw-NPS).
- **Design is breadth-oriented: one score per prompt, accuracy as the metric (no
  seed-level resampling or variance analysis is reported).**
- Findings: **requested count is the dominant factor**, then layout, then composition.
  All methods are weak above ~50 objects. Grid guidance is the best layout hint.
  A 14,400-image human study supports automated evaluation **up to count ~50**.
- Proposes a "finite resolvable regions" process model: undercount grows ~quadratically
  at low occupancy due to collision; coordinated layouts mitigate it.
- Implication: the descriptive question ("how often do models fail, and which factors
  matter") is essentially solved at scale. What it cannot answer — because of the
  one-sample-per-prompt design — is whether a given prompt is *ever* satisfiable, how much
  of the error is seed variance, and whether the generated count responds to N at all.

### Other counting evaluations
- **CountBench** (2024): 540 real images with 2–10 instances; evaluates *counting
  ability of VLMs*, not generation. Useful as a judge sanity check.
- **GeckoNum** (Kajić et al., 2024): numeracy-focused T2I benchmark; showed large
  deficits for counts > 4 and sensitivity to numeral vs word phrasing.
- **Evaluating Numerical Reasoning in T2I** (arXiv:2406.14774): models handle "one/two"
  but fail on arithmetic and larger numerosities.

---

## 2. Why it fails (mechanistic accounts)

1. **Text encoders do not represent cardinality compositionally.**
   CLIP/T5 embeddings for "five apples" are close to "apples"; the number token has weak
   causal influence. CountSteer (arXiv:2511.11253) shows hidden states form two
   distinguishable distributions depending on whether the count will be correct, and
   that a steering vector yields ~+4% accuracy.
2. **Cross-attention has no instance slot.** A single object token attends to many
   spatial regions; nothing enforces *k separate* instances.
   - CountGen / "Make It Count" (Binyamin et al., CVPR 2025) identifies "objectness"
     features that separate instances, then plans a layout and inpaints each instance.
   - CountCluster (arXiv:2508.10710) clusters cross-attention maps to allocate one
     cluster per instance (+18.5 pp average).
   - CountDiffusion (arXiv:2505.04347) does one-step denoising, counts with a detector,
     then corrects attention maps via universal guidance (training-free).
3. **Spatial capacity / collision.** NumBench's process model: with M resolvable
   regions and n requested objects, expected visible instances is
   M[1-(1-1/M)^n], giving an ~n²/M deficit. This predicts undercount that worsens with
   density and object size, and improvement from explicit grids.
4. **Dataset prior.** Training captions rarely state exact counts; "a bowl of apples"
   is more common than "seven apples". Models regress to canonical scene sizes
   (e.g., 1–3 salient objects), producing systematic undercount.
5. **No self-check at inference.** Diffusion samplers have no notion of the final count;
   errors are only observable after decoding.

---

## 3. Existing fixes and their limits

| Method | Type | Reported effect | Limits for practice |
|---|---|---|---|
| CountGen (CVPR 2025) | layout planning + per-instance inpainting | large gains on COCO-Count / T2I-CompBench | needs detector + inpainting stack, slow, open models only |
| CountDiffusion (2025) | training-free attention correction | improves count accuracy substantially over SD baselines | white-box access, per-step detector, compute heavy |
| CountCluster (2025) | cross-attention clustering | +18.5 pp average | white-box, open diffusion only |
| CountSteer (2025) | hidden-state steering | ~+4 pp | small effect, white-box |
| CountLoop (TMLR 2026) | iterative VLM planner + critic + attention masking | up to −57% counting error on high-instance benchmarks | complex pipeline, open diffusion, targets high counts |
| Grid / layout prompts (NumBench 2026) | prompt-side | best among guided layouts; helps high counts | not evaluated as a *budgeted* strategy at low counts |
| Prompt refinement (T2ICountBench 2026) | prompt-side | **no significant gain** | naive rewriting is not enough |

Takeaway: effective fixes exist but are **white-box, method-heavy, and evaluated on
high counts**. What a normal user with an API or a consumer GPU can do — resample,
rewrite, verify with a VLM, edit — has not been characterized with a cost budget.

---

## 4. Measurement problems (our opening)

1. **Judges are unaudited at the operating point.** Detectors miss occluded/merged
   instances and double-count reflections; VLMs are known to be poor counters
   themselves. GenEval 2 shows judge drift up to 17.7 pp. T2ICountBench reports human
   κ = 0.58 (moderate). Almost no paper reports judge↔human agreement *as a function
   of count and clutter*, which is exactly where judge error is largest.
2. **Single-sample reporting hides the distribution.** Most benchmarks generate 1–4
   images per prompt and report a binary. The full distribution p(k̂ | N) — bias,
   variance, over/under-count asymmetry, seed sensitivity — is rarely reported, yet it
   determines whether resampling can work at all.
3. **No compute/budget axis.** "Best-of-N with a verifier" is the first thing a
   practitioner tries, but accuracy-vs-images-generated Pareto curves are missing.
4. **Error types are lumped together.** Omission, merge/occlusion, duplicate
   (reflection/shadow), category substitution, and background clutter have different
   causes and different fixes. Counting a merged pair as "wrong" hides that the model
   *attempted* two objects.
5. **Low counts matter most.** Real use (icons, products, educational figures,
   storyboards) is N ≤ 10, where models look "almost right" and benchmarks are saturated
   or detector-limited.

---

## 5. Positioning of this project

We do **not** propose a new generative method or another counting benchmark. We propose an
**investigation of a question the existing sampling designs cannot answer**:

> When a requested count is wrong, is the error a stable property of the prompt
> (structural), or a seed-level lottery (stochastic) — and therefore, is resampling a fix
> or a waste of compute?

Why the existing work cannot answer it:

- **NumBench (2026)** is the largest descriptive benchmark (640k prompts, 1–100 objects,
  9 systems, calibrated detector metric, 14.4k human-validated images). Its design is
  breadth: one score per prompt and accuracy as the metric. It therefore cannot
  separate between-prompt from within-prompt variance, cannot estimate the slope of
  E[k̂ | N], and cannot tell whether a prompt is ever satisfiable. It also does not study
  interventions that a practitioner can apply (resampling, editing).
- **T2ICountBench (2026)** samples 4 images per prompt but collapses them into a single
  binary ("at least one of 4 correct"). It reports no distribution, no variance
  decomposition, and no reachability.
- **GenEval 2 (2025)** audits judge drift but evaluates skills, not the prompt×seed
  distribution.
- **CountLoop / CountGen / CountDiffusion / CountCluster / CountSteer** are white-box
  methods; they report accuracy gains, not how much of the residual error is structural.

Our unit of analysis is the **prompt × seed distribution** (16 seeds per prompt). The
deliverables are (i) number-response curves with slopes, (ii) an ICC-style variance
decomposition, (iii) reachability and success@k, and (iv) a cost-based decision rule for
resampling versus restructuring. This is a measurement/diagnosis contribution, which fits
the Investigation Track; it does not compete with NumBench on scale, and says so.

**Risk we accept:** if the slope is near 1 and ICC near 0 (all seed noise), the framing
loses its bite. The week-1 pilot is designed to detect that early; in that case we report
the negative result and pivot to judge bias and the cost of reachability.


# 3-minute proposal talk (11/03)

Target: 2:45 speaking + 15 s buffer. ~380–420 words.

---

**[0:00–0:25] Hook**

Show two images side by side: prompt "exactly seven apples", one image with 4, one with 11.

> This is the same prompt, two seeds. Text-to-image models cannot reliably produce a
> requested number of objects. For a product shot, a teaching slide, or synthetic
> training data, that is not a cosmetic error — the asset is unusable.

**[0:25–0:55] Why it matters / what is known**

> Prior work shows the failure is severe: at 1–15 objects, the best model reaches 43%
> exact-count accuracy; beyond 10 objects almost everything is below 10%. Benchmarks
> like GenEval are saturated at 2–4 objects, and GenEval 2 shows counting is still the
> weakest skill even for Gemini 2.5 Flash Image — about 70%.

**[0:55–1:25] The gap**

> Existing fixes are white-box: attention clustering, layout planning, iterative agents.
> They need model internals, a detector, and lots of compute. But a normal user has an
> API or a laptop GPU and a simple question: *what should I do with my budget of images?*
> Nobody has measured that. Also, everyone judges counts with a detector or a VLM, and
> almost nobody checks how wrong those judges are exactly where counts fail.

**[1:25–2:10] What we will do**

> We investigate two open models that fit an 8 GB GPU: SD1.5 and SDXL. We build a
> controlled prompt set — 12 categories, counts 1 to 12, three phrasings, plain versus
> cluttered scenes — and sample four seeds each, about 5,800 images.
>
> Three analyses.
> One: the error distribution, p(k-hat given N) — is the model biased low, or just noisy?
> Two: a judge audit — 720 human-labeled images, compare detector, VLM, and human, and
> see whether model rankings change with the judge.
> Three: an equal-budget intervention study — best-of-B resampling with realistic
> selectors, prompt rewriting and grid hints, and decoding settings. We report accuracy
> per generated image, not just the best case.

**[2:10–2:40] Expected results**

> We expect undercount bias that grows with N, judges that overestimate accuracy in
> cluttered scenes, resampling that helps up to about four images and then saturates, and
> layout prompts that only help above six objects. The output is a guideline table: for
> each count, the cheapest strategy that reaches a target accuracy.

**[2:40–2:55] Feasibility / close**

> We already have the generation pipeline running and a pilot on 150 images. The full
> study is about six GPU-hours of generation and 720 human labels. Everything will be
> released: prompts, images, labels, code.

---

## Anticipated questions

- **Isn't this already done by NumBench?** NumBench is high-count, detector-centric, and
  studies layout guidance. We target low counts, human-verified labels, judge error, and
  budgeted strategies — the practitioner's decision, not a new benchmark scale.
- **Why only two models?** Consumer-GPU constraint; the point is the error structure and
  the strategy comparison, which should transfer. One commercial model is optional.
- **What if the detector is too wrong?** That is one of our findings. Humans are ground
  truth; the detector is an instrument we calibrate.
- **Is prompt engineering too weak a contribution?** The contribution is the measurement
  and the decision rule, plus the negative results (what does *not* work).

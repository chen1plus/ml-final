# 3-minute proposal talk (11/03)

Target: 2:45 speaking + 15 s buffer. ~400 words.
**Do not name NumBench in the talk.** If asked, use the Q&A line at the bottom.

---

**[0:00–0:25] Hook**

Two images side by side, same prompt "seven apples": one has four, one has eleven.

> Same prompt, two seeds. This is the failure everyone has seen: the model ignores the
> number. What I want to show you is that we still do not know something basic about it —
> whether this is a property of the prompt, or a property of the dice roll.

**[0:25–0:55] What is known**

> Prior work is clear on the size of the problem. At one to fifteen objects, the best
> model reaches 43% exact-count accuracy. Beyond ten objects, almost every model is below
> ten percent. Counting is still the weakest skill even for the strongest current models.
> So the descriptive question — how often do models fail — has been answered at scale.

**[0:55–1:30] The gap**

> But accuracy hides the mechanism. Suppose a prompt is 30% accurate. That number is
> compatible with two completely different worlds. In world one, the model can never make
> six apples — every seed gives five. In world two, it succeeds one time in three, and
> you just need to retry. Those two worlds need opposite advice: restructure the scene,
> or resample. Nobody has separated them, because counting benchmarks sample one image
> per prompt.

**[1:30–2:15] What we will do**

> We treat the prompt times seed distribution as the unit of analysis. For each prompt we
> generate sixteen seeds. Three measurements.
>
> First, the response curve: does the average generated count actually move with the
> number we ask for? We estimate the slope. If it is near zero, the model is not reading
> the number at all.
>
> Second, variance decomposition: how much of the error is between prompts, and how much
> is between seeds? That ratio is exactly what tells you whether retrying can work.
>
> Third, reachability: for each prompt, did any of the sixteen seeds succeed? Prompts that
> never succeed are a different failure class.
>
> We also change only the numeral phrasing, and add a grid instruction, to see whether the
> slope itself can be moved.

**[2:15–2:40] Expected results**

> We expect a slope well below one, saturation around four to six objects, and a
> substantial fraction of prompts that never succeed in sixteen tries. From that we get a
> decision rule with real numbers: expected images per success, and the point where
> resampling should be abandoned for restructuring.

**[2:40–2:55] Feasibility / close**

> About 3,500 images, three GPU-hours on one laptop GPU, and 400 human labels to calibrate
> the counter. The generation and analysis pipeline already runs end to end. We will
> release prompts, images, labels, and code.

---

## Anticipated questions

- **Isn't this just a smaller counting benchmark?** No: a benchmark reports accuracy per
  prompt. We report the distribution over seeds, the prompt-vs-seed variance ratio, and
  per-prompt reachability. Those require repeated sampling, which existing benchmarks do
  not do.
- **Why only two models?** Consumer-GPU constraint. The quantities are model-relative;
  the method transfers.
- **What if the slope is close to one?** Then the interesting result is reachability and
  judge bias, and we report the negative result for that hypothesis.
- **What if the detector is wrong?** The 400 human labels calibrate it; every headline
  number is reported under both.
- **How is this different from NumBench?** (only if asked) NumBench measures *how often*
  models fail at 640k prompts, one score each. We measure *why the same prompt sometimes
  succeeds*, and whether that failure is repairable by resampling.

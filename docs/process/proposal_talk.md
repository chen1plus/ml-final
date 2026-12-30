# Proposal talk, slide by slide (講稿)

**Reconstruction, not a transcript:** the spoken lines below were rebuilt from the deck
text of `assets/proposal_talk_v2.pptx`, its own speaker notes, and the written script in
`docs/process/presentation_3min.md`. They are not a verbatim recording of what was said on the
day.

- Deck: `assets/proposal_talk_v2.pptx`, 7 slides, 16:9. Title metadata says
  "Prompt or Dice Roll? (v2)", created 2026-11-02, last modified 2026-12-02.
- Talk: 11/03, I2ML 2026 proposal presentation.
- Team 22: 王品媛、黃羿慈、陳弈嘉、謝承軒.
- Target length: 3:00. Beat boundaries below come from `docs/process/presentation_3min.md`.
  The deck's own speaker notes carry a second, slightly different set of stamps
  (for example slide 3 is stamped `[0:40–1:05]` there, and slides 4 and 5 share
  `[1:05–2:15]`); both are shown in the budget table and the difference is discussed
  under "Reconstruction notes".

---

## Time budget

The per-slide windows use the beat structure of `docs/process/presentation_3min.md` (Hook,
What is known, The gap, What we will do, Expected results, Feasibility / close),
mapped onto the seven slides. The talk sums to 3:00.

| Slide | Beat in `presentation_3min.md` | Window | Seconds | Stamp in the deck's own notes |
|---|---|---|---|---|
| 1 | Hook | 0:00–0:25 | 25 | `[0:00–0:20]` |
| 2 | What is known | 0:25–0:55 | 30 | `[0:20–0:40]` |
| 3 | The gap | 0:55–1:30 | 35 | `[0:40–1:05]` |
| 4 | What we will do, setup half | 1:30–1:50 | 20 | `[1:05–2:15]` (shared with slide 5) |
| 5 | What we will do, analysis half (same slide, repeated) | 1:50–2:15 | 25 | `[1:05–2:15]` |
| 6 | Expected results | 2:15–2:40 | 25 | none stamped |
| 7 | Feasibility / close | 2:40–2:55 | 15 | `[2:35–3:00]` |
| 7 | Landing, stop talking | 2:55–3:00 | 5 | included above |
| | **Total** | **0:00–3:00** | **180** | |

`docs/process/presentation_3min.md` states its target as "2:45 speaking + 15 s buffer" while its
own beats run to 2:55, so the last 5 seconds are treated here as landing time rather
than as new content. The script is about 400 words, which fits 2:45 to 3:00 at a normal
speaking rate.

---

## Slide 1: title

**On the slide (verbatim)**

- `Prompt or Dice Roll?`
- `When a text-to-image model draws the wrong number of objects, is the prompt to blame, or an unlucky seed?`
- `Members: 王品媛、黃羿慈、陳弈嘉、謝承軒`
- `Team 22` (small text box, top left)

**講稿 (0:00–0:25, Hook)**

> Hi, we are Team 22. Our project is called "Prompt or Dice Roll?" It asks one simple
> question. When a text-to-image model draws the wrong number of objects, is the prompt
> to blame, or was the random seed just unlucky?
>
> If you put two images side by side, same prompt, "seven apples", one has four and one
> has eleven. Same prompt, two seeds. That is the failure everyone has seen: the model
> ignores the number. What I want to show you is that we still do not know something
> basic about it, whether this is a property of the prompt, or a property of the dice
> roll.

*The second paragraph is the Hook beat of `presentation_3min.md`; the first is the
deck's own note for this slide. Either order works, the note is the shorter opener.*

**Time:** 25 s.

---

## Slide 2: ask for seven apples, get five

**On the slide (verbatim)**

- `Ask for seven apples, get five`
- `Counting is one of the weakest skills of text-to-image models, and existing benchmarks already show it.`
- `What benchmarks report:` / `How often models fail` / `A single accuracy number`
- `We want to know:` / `Try again?` / `Will a new seed fix the count?`

**講稿 (0:25–0:55, What is known)**

> Existing benchmarks show that counting is one of the weakest skills of text-to-image
> models, but they only tell us how often a model fails. We want to know: if we run the
> same prompt again, will it get the count right?
>
> Prior work is clear on the size of the problem. At one to fifteen objects, the best
> model reaches 43% exact-count accuracy. Beyond ten objects, almost every model is below
> ten percent. So the descriptive question, how often do models fail, has been answered
> at scale.

*First paragraph: deck note for this slide (it also exists as a Chinese version in the
note). Second paragraph: "What is known" beat of `presentation_3min.md`. Neither figure
is ours; both are attributed to prior work in the written proposal.*

**Time:** 30 s.

---

## Slide 3: a dice roll, or a stable failure?

**On the slide (verbatim)**

- `A dice roll, or a stable failure?`
- `Dice roll` / `Some seeds get it right` / `Retry and keep the right one`
- `Stable failure` / `Every seed fails the same way` / `Change the layout instead`
- `Our goal: tell these two cases apart, prompt by prompt`

**講稿 (0:55–1:30, The gap)**

> We believe the answer depends on why the count was wrong. If the error is just a dice
> roll, we can generate a few more images and keep the right one. If the error is a
> stable property of the prompt, retrying just wastes time, and we need to change the
> prompt instead, for example by arranging the objects in a grid. In our project, we test
> each prompt to see which case it is.
>
> Accuracy alone hides that distinction. Suppose a prompt is 30% accurate. In world one,
> the model can never make six apples, every seed gives five. In world two, it succeeds
> one time in three and you just need to retry. Those two worlds need opposite advice:
> restructure the scene, or resample. Nobody has separated them, because counting
> benchmarks sample one image per prompt.

*First paragraph: deck note for this slide. Second paragraph: "The gap" beat of
`presentation_3min.md`, kept because it is the argumentative core. Trim it if the
"one laptop GPU" material on slides 4 and 5 runs long.*

**Time:** 35 s.

---

## Slide 4: every prompt, 16 seeds (setup)

**On the slide (verbatim)**

- `Every prompt, 16 seeds`
- `Models` / `SD 1.5 and SDXL, one laptop GPU`
- `Main set` / `10 objects × 7 counts (2–10) = 70 prompts, 16 seeds each`
- `Interventions` / `Digit / word / “exactly”, and a grid layout (N = 4, 8)`
- `Counting` / `YOLO on every image; 400 hand labels check it`
- Analysis tree, left to right:
  - `1. Prompt or seed?` / `Share of variation (ICC)` with note `Overall split, with confidence intervals`
  - `2. Why counts go wrong` / `Follows N?  Too many or too few?` with note `Shows which fix fits each count, including untested ones`
  - `3. Each prompt` / `How often do the 16 seeds succeed?`
- `Compare the cost` / `Images per success:` / `retrying vs. new phrasing vs. grid` / `→ pick the cheapest`
- `Decision rule` / `Retry, rephrase, or use a grid, for each count`
- `Overall answer` / `Prompt or dice roll?`

**講稿 (1:30–1:50, What we will do, setup half)**

> In our method, we study two open-source models, Stable Diffusion 1.5 and SDXL. The main
> set has seventy prompts, and we generate every prompt with sixteen fixed seeds. We also
> test two changes on prompts with four and eight objects: writing the number as the digit
> 8, the word eight, or "exactly 8", and asking for a grid layout. We use a YOLO detector
> to count every image, and we hand-label four hundred images to check it and note what
> went wrong.

*Deck note for this slide, essentially unchanged.*

**Time:** 20 s.

---

## Slide 5: every prompt, 16 seeds (same slide, repeated)

**What this slide actually is.** Slide 5 is a duplicate of slide 4, not new content. Both
contain the same 33 shapes with the same shape ids and names, the same title, the same
four setup cells and the same analysis tree. Comparing the two slide XML files, the only
differences are the slide-number field (4 versus 5), an internal `p14:creationId`, and
the automatic advance time (38,248 ms versus 39,210 ms). The deck's own speaker notes
treat the pair as one long "method" window, `[1:05–2:15]`, with the first half of the
narration on slide 4 and the second half on slide 5.

**On the slide (verbatim)**

Identical to slide 4; see above.

**講稿 (1:50–2:15, What we will do, analysis half)**

> After testing, we first measure how much of the error comes from the prompt and how much
> from the seed. Next, we check how the counts go wrong: whether they follow the requested
> number, and whether they are too high or too low. To check it, for each prompt we compare
> three options: retrying the same prompt, a new phrasing, or a grid. We count how many
> images each one needs to get the right number, and pick the one that needs the fewest.
> Together, this gives our decision rule.

*Deck note for this slide. If presenting live, either advance past this slide immediately
or delete it; it adds no visual information over slide 4.*

**Time:** 25 s.

---

## Slide 6: expected results and evaluation

**On the slide (verbatim)**

- `Expected results and evaluation`
- `We expect` / `Many count errors are just bad luck: running the same prompt again with a new seed should often fix them.`
- `Final output: a practical rule` / `When to retry` / `When to change the layout` / `How many images each success costs`
- `Confidence intervals over prompts` / `Not over individual images`
- `Annotator agreement` / `Our two labelers must agree well`
- `Training / test split` / `Retrying tested on unused seeds`

**講稿 (2:15–2:40, Expected results)**

> We expect that many count errors are just bad luck, so retrying with a new seed should
> often fix them. Our final output is a simple rule: when to retry, change the wording, or
> use a grid. We test the rule on new seeds, and we will report the results even if they go
> against our expectation.
>
> Concretely, we expect a slope well below one, saturation around four to six objects, and
> a substantial fraction of prompts that never succeed in sixteen tries. From that we get a
> decision rule with real numbers: expected images per success, and the point where
> resampling should be abandoned for restructuring.

*First paragraph: deck note for this slide (also present in Chinese). Second paragraph:
"Expected results" beat of `presentation_3min.md`. The "four to six objects" figure is the
team's expectation, not a measured result.*

**Time:** 25 s.

---

## Slide 7: timeline and division of work

**On the slide (verbatim)**

- `Timeline and division of work`
- Milestones: `This week` / `Small pilot`; `Mid-November` / `All images generated`;
  `Early December` / `Analysis done`; `Dec 17` / `Presentation`
- Table:

| Work | Member | Deadline |
|---|---|---|
| Sampling | 陳弈嘉、謝承軒 | 11/22 |
| Evaluation & labeling | 王品媛、黃羿慈 | 11/29 |
| Interventions | 陳弈嘉、謝承軒 | 12/5 |
| Analysis | 王品媛、黃羿慈 | 12/12 |
| Writing & coordination | 王品媛、黃羿慈、陳弈嘉、謝承軒 | 12/16 |

**講稿 (2:40–3:00, Feasibility / close)**

> About 3,500 images, three GPU-hours on one laptop GPU, and 400 human labels to calibrate
> the counter. The generation and analysis pipeline already runs end to end. We will
> release prompts, images, labels, and code.
>
> Here is our timeline and division of work. Thank you for listening.

*The first paragraph is the close beat of `presentation_3min.md`. The deck has no
feasibility slide, so those numbers are spoken over slide 7. The second paragraph is the
deck's own note for this slide.*

**Time:** 20 s, of which the last 5 s are landing.

---

## Anticipated questions

The first five entries are copied and lightly adapted from the "Anticipated questions"
section of `docs/process/presentation_3min.md`. The last two are new and answer the two TA
comments recorded in `docs/process/ta_feedback.md` (TA-1: detector calibration over count;
TA-2: more prompt templates and more complex scenes).

- **Isn't this just a smaller counting benchmark?** No: a benchmark reports accuracy per
  prompt. We report the distribution over seeds, the prompt-versus-seed variance ratio,
  and per-prompt reachability. Those need repeated sampling, which existing benchmarks do
  not do.
- **Why only two models?** Consumer-GPU constraint. The quantities are model-relative;
  the method transfers.
- **What if the slope is close to one?** Then the interesting result is reachability and
  judge bias, and we report the negative result for that hypothesis.
- **What if the detector is wrong?** The 400 human labels calibrate it; the N-trend and the
  exact rates are reported under both, with the detector's measured bias stated.
- **How is this different from NumBench?** (only if asked) NumBench measures *how often*
  models fail at 640k prompts, one score each. We measure *why the same prompt sometimes
  succeeds*, and whether that failure is repairable by resampling. Note the standing rule
  from `presentation_3min.md`: **do not name NumBench in the talk.** The deck does not
  name it anywhere, which we verified across all seven slides.
- **"Won't YOLO itself get worse as the count grows, so your high-count conclusions are
  about the detector and not about the model?" (TA-1)** We are adding a detector
  calibration arm: 400 hand-labeled images, stratified over the requested count, so the
  audit reports the same statistics at every N instead of one aggregate number. We report
  YOLO-versus-label exact agreement, signed bias (detector count minus human count), and
  the N-trend of accuracy measured by each of the two instruments, then re-run the trend
  on the bias-corrected detector counts. The audit ends with an explicit verdict: either
  the downward trend flips when humans count (in which case it was the detector), or the
  direction survives and only the steepness changes, or detector error does not explain it
  at all. What the arm does not fix is that 400 images cannot cover every prompt or every
  error type, and that touching instances are hard for human annotators too, so it is a
  correction with a stated assumption, not a proof.
- **"Three templates and one scene only test a narrow slice of how people actually
  prompt. Shouldn't you widen it?" (TA-2)** Yes, and we have: the suite is now five
  phrasings (numeral, word, explicit "exactly N, no more, no fewer", collection "a set of
  N", and casual "Can you show me a picture with N ...") crossed with three
  scene-complexity levels (plain white table, cluttered wooden table, and a
  category-specific realistic location such as "on a kitchen counter next to a cutting
  board and a bowl"), at N of four and eight. The numeral-on-plain cell reuses the
  sixteen-seed main grid as the reference, so each new condition is a paired contrast
  against the same baseline, on intercept and slope, and we can compare the cost of each
  fix in images per success. It still covers ten COCO categories, English prompts, and two
  open models, and the realistic-location condition is one template per category, so scene
  effects are entangled with that one phrasing of the scene.

---

## Reconstruction notes and ambiguities

1. **Slides 4 and 5 are the same slide.** The XML comparison above is the evidence: same
   shape inventory, same text, only the slide number and timings differ. Slide 5 carries
   the second half of the method narration in its notes. It is described here as a
   repeated slide, and no new slide content was invented for it.
2. **Two clocks disagree in the middle of the talk.** `presentation_3min.md` gives the
   gap 35 s and the method 45 s; the deck's speaker notes give slide 3 only 25 s and the
   method window 70 s. The budget table follows `presentation_3min.md` and lists the deck
   stamps for comparison. Which one was actually used on 11/03 is not recorded in the
   repo.
3. **`presentation_3min.md` is slightly inconsistent with itself:** it targets 2:45 of
   speaking plus a 15 s buffer, but its last beat ends at 2:55. Handled by treating
   2:55 to 3:00 as landing time.
4. **The deck has no feasibility slide,** so the close beat of the written script (images,
   GPU-hours, 400 labels, release) has to be spoken over the timeline slide. The "400
   hand labels" figure does appear on slide 4.
5. **Slide 6's deck note has no time stamp.** Its window here (2:15–2:40) is inferred from
   the neighbours (`[1:05–2:15]` on slide 5, `[2:35–3:00]` on slide 7).
6. **Slide 1 carries no date** and no course or track label; the only identifier is the
   `Team 22` text box.
7. **Speaker notes exist for all seven slides** and are the closest thing to a record of
   the delivered lines. Slides 2, 3 and 6 also carry Chinese text in their notes, which
   reads as a translation of the same lines rather than as a separate script.

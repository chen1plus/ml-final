# Deviations from the proposal, and why

The proposal (`docs/proposal.md`) is kept unchanged as the record of what we promised.
This file records every place where the finished project departs from it, so that the
report's numbers can be read against the right expectations. Each entry says what was
planned, what was done, and whether it weakens a claim.

## D1. SDXL coverage is the main arm only, at k = 8

**Planned:** two models (SD1.5 and SDXL), all conditions, 16 seeds on the main grid,
~3,500 images in total.

**Done:** SD1.5 covers all four arms (2,240 images, k = 16 on the main arm); SDXL covers
the main arm only, at k = 8 (560 images). 2,800 images in total.

**Why:** the study ran on one RTX 4060 Laptop with 8 GB of VRAM. SDXL at 768 px runs at
8.25 s per image with the text encoders on CPU, against 3.6 s for SD1.5 at 512 px; the
full four-arm grid for both models would have cost about five hours of generation.
The main arm is where RQ1-RQ3 live, so that is the arm SDXL keeps.

**What it costs:** the intervention results (RQ4) are measured on SD1.5 only, so their
generality across models is untested. With 8 seeds the reachability bound for a 0/8
prompt is 31% rather than the 19% of a 0/16 prompt, so SDXL "unreachable" prompts are
weaker evidence than SD1.5 ones; both are reported with their bound. The cross-model
comparison in the report is therefore about the response curve and the variance split,
not about the interventions.

## D2. One annotator, and that annotator is an AI assistant

**Planned:** 400 hand-labeled images, 200 per model, two annotators, Cohen's κ between
them, adjudication of disagreements.

**Done:** 400 images labelled by a single annotator, blind to the requested count
(section "Labeling protocol" in the report). The labels are used as the reference for the
detector audit, exactly as the TA asked, but no second human annotator was available, so
**κ is not an inter-human agreement coefficient**. What the report does contain is the
agreement between the detector and the labels, stratified by requested count.

**Why:** the labeling was done on this machine, in one session, without a second person.
Producing invented human labels would have been worse than saying this plainly.

**What it costs:** the audit can still show *where* the detector drifts with the count and
whether the reported trend survives when the reference is a careful count rather than the
detector. It cannot show that a second human would have agreed. `countprobe/label_tool.py`
builds the same stratified sheet for a real annotator, and the repo's labeling columns
carry an `annotator` field, so a second pass (and a genuine κ) can be added without
touching the analysis.

## D3. The sample is stratified by requested count, not by count x model

**Planned:** 400 images with a per-model target.

**Done:** the 400 images are sampled evenly over the seven requested counts and split
across the two models in proportion to what each model generated, with categories taken
round-robin inside each count stratum.

**Why:** equal allocation over counts is what the TA's request needs; within a count the
sample should reflect the bank rather than a hand-set quota.

**What it costs:** the per-model split is not exactly 200/200, so per-model agreement on
the audit is noisier than the pooled number. Per-stratum and per-model counts are printed
by `countprobe/audit.py` so the reader can see the sample sizes behind every cell.

## D4. Generation settings

**Planned:** 512 px / 24 steps for SD1.5, 768 px for SDXL, no further specification.

**Done:** both models at 24 steps, guidance 7.0, fp16, the stock scheduler of each
pipeline, deterministic per-prompt seeds derived from the prompt id (CRC32), one image
per (prompt, seed).

**What it costs:** nothing for internal comparisons, since every arm shares the settings.
Numbers will not match a paper that used a different sampler or step count, so the
report compares cells within this run, never absolute accuracies with published tables.

## D5. The detector audit uses a single detector and confidence threshold for the headline

**Planned:** YOLO11-x at two confidence thresholds, all headline results under both.

**Done:** counts are extracted at 0.15, 0.25 and 0.5 from a single detection pass;
0.25 is the pre-registered headline threshold, and the report states the sensitivity at
the other two thresholds where it matters.

**What it costs:** a threshold is still a choice. The audit is what bounds that choice:
if the detector's bias by count is small relative to the effect we report, the conclusion
does not hinge on the threshold.

## D6. Timeline

**Planned:** analysis in week 5, judge audit in week 6, figures in week 7, presentation
12/17.

**Done:** the pipeline and the design extension were built first, generation and analysis
finished on 12/03, in time for the 12/17 presentation slot.

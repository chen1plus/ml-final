# Preliminary Study & Feasibility Memo

Date: 2026-10-24
Machines: Apple M3 / 16 GB (this machine), RTX 5060 laptop (8 GB VRAM, team), one or two
additional machines.

This memo answers one question: **should we commit to this direction?**
It separates (A) scientific feasibility — is the question open and measurable? — from
(B) technical feasibility — can we run the sampling design with our hardware?

---

## A. Scientific feasibility (strong)

The failure is documented with human labels; the *diagnostic* question is not.

| Source | Protocol | Key number |
|---|---|---|
| T2ICountBench (arXiv:2503.06884) | 15 models, 1–15 objects, 5 annotators, "any of 4 correct" | best model 43%; 6–10 objects → 10–30%; 11–15 → <10% |
| GenEval 2 (arXiv:2512.16853) | 8 models, 23k human judgments, counts 2–7 in compositions | counting is the **weakest** skill: Gemini 2.5 Flash Image 70.1%, SDXL 28.7% |
| NumBench (arXiv:2608.28206) | 640k prompts, counts 1–100, 9 systems, **one score per prompt** | count is the dominant factor; all methods weak > 50; grid guidance best |
| GenEval vs human audit (GenEval 2) | 8 models, 3 years of outputs | automatic score can deviate **17.7 pp** from humans |

**The gap we can defend.** All of the above report *accuracy*. None separates:

1. **Response**: does E[k̂] move with N, and with what slope? Accuracy can be low while
   the model still tracks N; the reverse is also possible.
2. **Variance**: between-prompt (structural) vs within-prompt (seed). With one sample per
   prompt these are confounded — including in NumBench's 640k-prompt design.
3. **Reachability**: does *any* seed satisfy the prompt? A prompt that never succeeds in 16
   tries is a different failure class from one that succeeds 1 in 6.

That separation is what determines the practical advice (resample vs restructure), and it
is a measurement/diagnosis contribution, not a bigger leaderboard.

## B. Technical feasibility (feasible, with one constraint)

### What is already built

```
prompts.py             prompt suite (categories × counts × phrasings × scenes)
generate.py            SD1.5 / SDXL, deterministic seeds, restartable image bank
judges.py              YOLO11 (COCO) counting at 3 confidence thresholds
analyze.py             exact-match, signed bias, p(k̂|N)
analyze_reliability.py response slope, ICC, reachability, success@k
contact_sheet.py       human counting / figure grids
```

Smoke test: 2 generated images went end-to-end through generation → manifest → YOLO →
statistics → figures. That validates the code paths, not the effect size.

### Constraint found: checkpoint download is throttled here

- Hugging Face CDN from this network: **~36 KB/s** (measured). SD1.5 (~4 GB) ≈ 30 h;
  SDXL (~7 GB) ≈ 50 h. Not practical on this machine.
- A keyless hosted endpoint (Pollinations) produced 3 usable images then returned
  **HTTP 402**. Its model/version is hidden, so it is unusable for the study anyway.
- `hf-mirror.com` and ModelScope: ~35–110 KB/s.

Conclusion: **run generation on the team's RTX 5060** (or the university network).
Nothing else in the plan changes.

### Sampling design and projected cost

| Stage | Volume | Throughput (estimate) | Wall time |
|---|---|---|---|
| SD1.5, 512 px, 24 steps | 1,760 images | 0.8–1.5 s/img | 30–45 min |
| SDXL, 640–768 px, 30 steps | 1,760 images | 4–6 s/img | 2–3 h |
| YOLO11x judging | 3,520 images | 0.05–0.1 s/img | 3–6 min |
| Diagnostic pilot (3 prompts × 16 seeds) | 48 images | — | ~1 min |
| Human labels | 400 images × 2 annotators | ~8 s/img | ~1.8 person-hours |

Disk: ~1.5 GB at 512 px, ~5 GB at 768 px. VRAM: SD1.5 fp16 < 4 GB; SDXL fp16 +
attention slicing < 8 GB at 640–768 px.

### Go / no-go checklist for week 1

The pilot has to answer: *is there a signal to measure?*

- [ ] Run 3 prompts (e.g., apple N=4, cup N=8, dog N=10) × 16 seeds on SD1.5.
- [ ] Does mean counted k̂ differ across N? If every N gives the same mean, H1 is
      confirmed (number insensitivity) — good for us.
- [ ] Do seeds actually vary at all? If k̂ is identical for all 16 seeds, the "seed
      lottery" framing collapses (within-prompt variance ≈ 0) and we pivot to
      reachability + judge bias.
- [ ] Do YOLO counts agree with manual counts on ≥ 20/24 sampled images? If not, the
      judge audit becomes the first contribution and we add a VLM judge.
- [ ] Does SDXL fit at 640 px in 8 GB? If not, document the fallback.

The first three boxes determine whether the proposal's framing survives. If they fail,
we still have a project, but it is a different one (judge audit + capacity analysis), and
we should know that in week 1, not week 6.

## C. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Slope near 1 and ICC near 0 (seed noise only) | Medium | pre-registered pivot: report the negative result, focus on reachability and judge bias |
| Model nearly deterministic across seeds | Low–Medium | document; use different samplers/steps or SDXL as the varying model |
| 8 GB VRAM cannot hold SDXL at 768 | Medium | 640 px + attention slicing; or SD2.1-base as the second model |
| Detector domain gap on generated images | High | human audit is a deliverable; report all results under detector and human labels |
| Human labels too slow | Low | 400 images, 2 annotators, 8 s/image |
| Scope creep into method design | Medium | fixed intervention list; no training, no white-box access |

## D. Verdict

**Go.** The descriptive question is answered at scale, but the diagnostic decomposition is
not, and it is the part that determines what a user should do. The sampling design is
cheap (~3,500 images, ~3 GPU-hours), the code is smoke-tested, and the pilot has a clear
falsification criterion. The only blocker found is local bandwidth, which the team's GPU
machine resolves.

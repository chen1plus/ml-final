# Preliminary Study & Feasibility Memo

Date: 2026-10-21
Machines available: Apple M3 / 16 GB (this machine), RTX 5060 laptop (8 GB VRAM, team),
plus one or two additional machines.

This memo answers one question: **should we commit to this direction?**
It separates (A) scientific feasibility — is there a real, measurable gap? — from
(B) technical feasibility — can we run the experiments with the hardware we have?

---

## A. Scientific feasibility (strong)

The failure is documented with human labels at exactly the counts we plan to study.
We do not need to discover it; we need to explain and repair it.

| Source | Protocol | Key number |
|---|---|---|
| T2ICountBench (arXiv:2503.06884) | 15 models, 1–15 objects, 5 human annotators, success = 1 of 4 samples | best model 43%; counts 6–10 → 10–30%; 11–15 → <10%; no model > 50% |
| GenEval 2 (arXiv:2512.16853) | 8 models, 23k human judgments, counts 2–7 in compositions | counting is the **weakest** skill: Gemini 2.5 Flash Image 70.1%, SDXL 28.7% |
| NumBench (arXiv:2608.28206) | 640k prompts, counts 1–100, 5 commercial + 2 open models | count is the dominant factor; all methods weak > 50; grid guidance best among layouts |
| GenEval vs human audit (GenEval 2) | 8 models, 3 years of outputs | automatic score can deviate **17.7 pp** from humans → judge audit is necessary |

**Gap we can defend.** The existing work is either (a) huge and detector-centric at high
counts (NumBench), (b) human-labeled but single-sample and intervention-free
(T2ICountBench), or (c) a white-box method paper with no cost/benefit comparison against
trivial baselines (CountGen, CountDiffusion, CountCluster, CountSteer, CountLoop).
Nobody reports, at low counts:
- the full distribution p(k̂ | N) over seeds,
- judge↔human agreement as a function of N and clutter,
- accuracy-per-generated-image for the strategies a practitioner can actually use.

That is a legitimate Investigation Track contribution: measurement + error anatomy +
budgeted remedies + guidelines.

## B. Technical feasibility (feasible, with one constraint found)

### What we built and ran

A complete, reproducible pipeline is in this repo:

```
prompts.py     720-prompt factor design (12 categories × 10 counts × 3 phrasings × 2 scenes)
generate.py    SD1.5 / SDXL, deterministic seeds, restartable image bank
judges.py      YOLO11 (COCO) counting at 3 confidence thresholds
analyze.py     exact-match, signed bias, p(k̂|N) heatmap
contact_sheet.py  human counting / figure grids
```

Smoke test executed end-to-end on 2 generated images:
`N=2 apples` → YOLO counted 2 at conf 0.15/0.25/0.5; analysis and both figures produced.
This validates the code paths (generation → manifest → judge → stats → plots), not the
effect size.

### Constraint discovered: checkpoint download is throttled here

- Hugging Face CDN throughput from this network: **~36 KB/s** (measured, 3 tries).
  SD1.5 is ~4 GB → ~30 h; SDXL ~7 GB → ~50 h. Not practical on this machine.
- A keyless hosted endpoint (Pollinations) produced 3 usable images, then returned
  **HTTP 402 (payment required)** — the free quota is gone. It is also not reproducible
  (model/version hidden), so it is unsuitable for the actual study.
- `hf-mirror.com` and ModelScope were also ~35–110 KB/s.

Conclusion: generation must run on the team's RTX 5060 (or the university network),
not on this laptop. Nothing else about the plan changes.

### Projected cost on the RTX 5060

| Stage | Volume | Throughput (estimate) | Wall time |
|---|---|---|---|
| SD1.5, 512 px, 24 steps | 2,880 images | 0.8–1.5 s/img | 40–70 min |
| SDXL, 768 px, 30 steps | 2,880 images | 4–6 s/img | 3–5 h |
| YOLO11x judging | 5,760 images | 0.05–0.1 s/img | 5–10 min |
| Pilot (144 images, SD1.5) | 144 | — | ~4 min |
| Human labels | 720 images × 2 annotators | ~8 s/img | ~3.2 person-hours |

Disk: ~2 GB for 5,760 PNGs at 512 px, ~10 GB at 768 px. VRAM: SD1.5 fp16 < 4 GB;
SDXL fp16 + attention slicing < 8 GB at 768 px.

### Go / no-go checklist for week 1

- [ ] `scripts/pilot.ps1` produces 144 images and a non-flat accuracy curve on the 5060.
- [ ] YOLO counts agree with a manual count on ≥ 20/24 randomly chosen pilot images
      (if not, the judge audit becomes the first contribution, and we add a VLM judge).
- [ ] SDXL fits in 8 GB at 768 px; if not, drop to 640 px and document it.
- [ ] Two annotators reach κ ≥ 0.6 on 50 images; if not, tighten the annotation guide
      (explicit definition of an instance, occlusion rule, reflection rule).

If the first two boxes fail, fall back to: SD1.5 only + human labels on a stratified
subset (the analysis and the budget comparison still stand).

## C. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Download/network limits at the team's location too | Low | run at university; or use a 1.1 GB tiny SD checkpoint for a dry run only |
| 8 GB VRAM cannot hold SDXL at 768 | Medium | 640 px + attention slicing; or SD2.1-base as the second model |
| Detector domain gap on generated images | High | human audit is a deliverable; report all results under detector and human labels |
| Human labels too slow | Low | 720 images, stratified, 2 annotators; 8 s/image |
| Scope creep into method design | Medium | interventions fixed to 4; no training, no white-box access |

## D. Verdict

**Go.** The scientific gap is real and the effect sizes in the literature are large
(20–70 pp), so a 5,800-image study is more than powered to detect them. The only
blocker found is local bandwidth, which the team's GPU machine resolves; the code is
written and smoke-tested. The main scientific risk is not "will we see failures" but
"will our judge be good enough to trust the numbers" — which is now an explicit part of
the project rather than a hidden assumption.

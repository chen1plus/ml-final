# Prompt or Dice Roll? Decomposing Object-Count Failures in Text-to-Image Models

I2ML 2026 Term Project (Investigation Track), Team 22, National Tsing Hua University:
陳奕嘉, 謝承軒, 王品媛, 黃羿慈.

**Question.** When a text-to-image model draws the wrong number of objects, is the failure
a property of the *prompt* (so the prompt must change) or of the random *seed* (so
retrying helps)? Benchmarks report one score per prompt, which cannot tell these apart.
We sample every prompt with many fixed seeds and study the whole distribution: response
curve (RQ1), prompt-versus-seed variance (RQ2), reachability and the cost of retrying
(RQ3), and prompt rewording (RQ4). The automatic counter (YOLO11x) is audited against
500 blind human counts.

**Full report: [`docs/final_report.md`](docs/final_report.md).**

---

## Contents

1. [Main results](#main-results)
2. [Repository layout](#repository-layout)
3. [Setup](#setup)
4. [Data: what is included and how to get the rest](#data-what-is-included-and-how-to-get-the-rest)
5. [Reproducing the results](#reproducing-the-results)
6. [Where each result is](#where-each-result-is)
7. [Limitations](#limitations)

---

## Main results

| Model | Images | YOLO slope of count on N [95% CI] | Exact rate, N = 2 → 10 | Prompts reachable |
|---|---:|---|---|---|
| SD1.5 | 2,240 (main arm 1,120, 16 seeds) | 0.89 [0.70, 1.10] | 0.61 → 0.09 | 91.4% in 16 seeds |
| SDXL | 560 (main arm, 8 seeds) | 1.28 [1.06, 1.53] | 0.74 → 0.12 | 82.9% in 8 seeds |
| FLUX.1-schnell (4-bit) | 1,200 (main arm 560, 8 seeds) | 0.97 [0.85, 1.09] | 0.76 → 0.24 | 92.9% in 8 seeds |

- **RQ1. The number is read, but the counts are widely dispersed.** At N = 10 the SD1.5
  mean is 8.71, yet only 9% of images are exact.
- **RQ2. Small-count failures are mostly seed luck.** Within-count ICC on SD1.5 is at most
  0.25 for N ≤ 5 and about 0.33 at N = 6–8; no SDXL per-N interval excludes zero.
- **RQ3. Retrying works, at a price.** On SD1.5 one exact image costs 1.6 images at
  N = 2 and 11.4 at N = 10. A prompt with 0/16 exact images has a per-seed success
  probability of at most 17.1% (95% upper bound).
- **RQ4. Rewording moves the count but not the accuracy.** "Exactly N" adds +1.40
  objects and a cluttered scene removes 1.37, but none of 21 contrasts raised the
  exact-count rate. On FLUX.1-schnell none of the 12 phrasing contrasts helped either,
  and rewording barely moves the count (pooled differences within 0.2).
- **Audit.** YOLO under-counts large piles (bias −2.74 at N = 10). The accuracy trend
  survives the change of counter, but the response-curve slope depends on it.
- **A newer model.** FLUX.1-schnell counts better (overall exact rate 0.41 against 0.28
  and 0.31 at 8 seeds) and retrying is cheaper, but seed luck is still the largest
  share of the error (about 62%).

**Practical rule:** retry first; stop after 0/16; do not expect rewording to help
(report Section 7).

---

## Repository layout

```
.
├── README.md
├── requirements.txt          pinned Python dependencies (Python 3.11)
├── countprobe/               the study code (a Python package)
│   ├── prompts.py            prompt templates, scenes, layouts, deterministic seeds
│   ├── design.py             the four experiment arms and their seed budgets
│   ├── generate.py           image generation: SD1.5, SDXL, FLUX.1-schnell (NF4)
│   ├── judges.py             YOLO11x counting at confidence 0.15 / 0.25 / 0.5
│   ├── analyze.py            exact match, signed bias, count distributions
│   ├── analyze_reliability.py  RQ1–RQ3: response curve, ICC, reachability, success@k
│   ├── analyze_interventions.py RQ4: paired contrasts and the retry decision table
│   ├── audit.py              YOLO vs human labels (agreement, bias, kappa, slopes)
│   ├── label_tool.py         blind HTML labelling sheet and sampler
│   └── contact_sheet.py      image contact sheets
├── scripts/                  pipeline drivers and helpers
│   ├── run_study.sh          whole pipeline: generate → count → analyse (restartable)
│   ├── _env.sh               environment (repo-local caches, .venv on PATH)
│   ├── download_models.py    prefetch the SD1.5 and SDXL weights
│   ├── chain_finish.sh, prepare_labels.sh   unattended runs and label preparation
│   ├── make_label_sample.py, make_blind_sheets.py, make_label_sheets.py
│   ├── assemble_labels.py    join raw hand counts to the sample map
│   ├── compare_annotators.py human vs earlier AI labels
│   ├── inter_annotator.py    agreement between the two human annotators
│   ├── threshold_sensitivity.py  re-analysis at confidence 0.15 / 0.25 / 0.5
│   ├── flux_summary.py       three-model tables at 8 seeds, FLUX audit by object
│   ├── make_examples_figure.py   example-image figure for the report
│   ├── make_deck.py          builds the final talk slides from the results
│   └── fill_report.py        copies figures into docs/figures and checks report links
├── notebooks/
│   ├── kaggle_flux.ipynb     FLUX.1-schnell generation + counting on a Kaggle T4 (main arm)
│   └── kaggle_flux_phrasing.ipynb  the same for the phrasing arm (640 images, one GPU)
├── tests/                    unit tests (35 tests)
├── results/
│   ├── study/                manifests, YOLO counts and every analysis output
│   └── labels/               human labels, sample maps, earlier AI labels
├── docs/
│   ├── final_report.md       the final report
│   ├── figures/              figures used in the report
│   └── process/              proposal, literature review, feasibility memo,
│                             TA feedback, deviations log, talk scripts
└── assets/                   slides: proposal talk and final talk; Report/ holds the LaTeX report
```

---

## Setup

The SD1.5/SDXL study and all analyses were run with Python 3.11 and the versions pinned
in `requirements.txt` (PyTorch 2.15.0, diffusers 0.43.0, transformers 5.25.0,
ultralytics 8.4.225, pandas 3.1.2, SciPy 1.17.1, statsmodels 0.15.0).

```bash
git clone https://github.com/chen1plus/ml-final.git
cd ml-final
uv venv --python 3.11 .venv                 # or: python3.11 -m venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
source scripts/_env.sh                      # repo-local caches; puts .venv/bin on PATH
```

On Windows, run the Python commands with `PYTHONUTF8=1` set.

Hardware: the analyses need only a CPU. Generation used one RTX 4060 Laptop GPU (8 GB)
for SD1.5 and SDXL, and a free Kaggle T4 (16 GB) for FLUX.1-schnell.

---

## Data: what is included and how to get the rest

There is no external dataset: every image was generated for this study from fixed
prompts and seeds.

| Data | In the repository? | How to get it |
|---|---|---|
| Prompt list and seeds | yes, in code | `countprobe/prompts.py`, `countprobe/design.py`; each seed is a CRC32 of the prompt id |
| Image manifests (prompt, seed, model, settings for every image) | yes | `results/study/manifest_{sd15,sdxl,flux}.jsonl` |
| YOLO counts for every image | yes | `results/study/yolo_{sd15,sdxl,flux}.jsonl`, `yolo_counts.jsonl` |
| Human labels (400 SD + 100 FLUX) and sample maps | yes | `results/labels/` |
| Generated images (4,000 PNGs) | no (several GB) | regenerate with Section 5.2; the seeds make the SD images reproducible |
| Model weights | no | downloaded from Hugging Face: `stable-diffusion-v1-5/stable-diffusion-v1-5`, `stabilityai/stable-diffusion-xl-base-1.0`, `black-forest-labs/FLUX.1-schnell` (gated: accept the license and use an `HF_TOKEN`) |
| YOLO11x weights | no | `yolo11x.pt`, downloaded automatically by ultralytics |

Files in `results/labels/`:

- `sample.csv`, `sample_sd15.csv`, `sample_sdxl.csv`: which image each label id refers to.
- `raw_H.csv` → `labels_human.csv`: the 400 human counts (the audit reference).
- `raw_A.csv`, `raw_B.csv` → `labels.csv`: an earlier AI-generated label set, kept for comparison only.
- `sample_flux.csv`, `raw_flux.csv` → `labels_flux.csv`: the 100 FLUX.1-schnell human counts.
- `raw_H2_sd.csv`, `raw_H2_flux.csv` → `labels_human2.csv`, `labels_flux2.csv`: the second annotator's independent counts of the same 500 images, used only for inter-annotator agreement.

---

## Reproducing the results

### 5.1 Re-run every analysis from the committed counts (no GPU, a few minutes)

This regenerates every number, table and figure in the report.

```bash
# RQ1–RQ3 and RQ4
python -m countprobe.analyze_reliability --run results/study --conf 0.25 \
    --labels results/labels/labels_human.csv
python -m countprobe.analyze_interventions --run results/study --conf 0.25

# counter audit: 400 SD labels, then 100 FLUX labels
python -m countprobe.audit --labels results/labels/labels_human.csv \
    --judge results/study/yolo_sd15.jsonl,results/study/yolo_sdxl.jsonl \
    --conf 0.25 --out results/study/audit
python -m countprobe.audit --labels results/labels/labels_flux.csv \
    --judge results/study/yolo_flux.jsonl --conf 0.25 --out results/study/audit_flux

# threshold sensitivity, human vs AI labels, three-model tables
python scripts/threshold_sensitivity.py
python scripts/compare_annotators.py
python scripts/inter_annotator.py
python -m scripts.flux_summary --run results/study --out results/study/flux

# copy figures into docs/figures and check the report's figure links
python -m scripts.fill_report --run results/study --report docs/final_report.md

# tests
python -m unittest discover -s tests -p 'test_*.py'
```

### 5.2 Regenerate the images and counts (GPU)

SD1.5 and SDXL (about 4 hours on an 8 GB GPU):

```bash
python scripts/download_models.py           # SD1.5 + SDXL weights into .cache/
bash scripts/run_study.sh                   # generate → YOLO count → all analyses
```

FLUX.1-schnell (about 3.5 hours on a T4 for the main arm and 4.2 hours for the phrasing arm). FLUX.1-schnell is a 12B model: even in 4-bit
with CPU offload it needs a GPU with about **16 GB of memory**, so it does not run on the
8 GB laptop GPU used for SD1.5/SDXL. We therefore ran it on Kaggle's free T4 (16 GB),
and the notebook is the recommended way to reproduce it without a large GPU of your own.
The notebook only wraps the repository code (it clones this repo and calls
`countprobe.generate` and `countprobe.judges`), so it produces the same files as the local
commands below.

1. Open `notebooks/kaggle_flux.ipynb` on Kaggle. Set the accelerator to a T4 GPU and
   turn internet on.
2. Accept the FLUX.1-schnell license on its Hugging Face page, create a read token, and
   add it under Kaggle *Secrets* as `HF_TOKEN`.
3. Run all cells. Copy the outputs `manifest_flux.jsonl`, `yolo_flux.jsonl` and
   `run_flux.json` into `results/study/` (images into `results/study/images/flux/`).
   For the phrasing arm (640 images), run `notebooks/kaggle_flux_phrasing.ipynb` the same
   way, on one GPU, and append its `manifest_flux.jsonl` and `yolo_flux.jsonl` rows to
   the files from step 3.
4. Merge the counts and re-run Section 5.1:

```bash
cat results/study/yolo_sd15.jsonl results/study/yolo_sdxl.jsonl results/study/yolo_flux.jsonl \
    > results/study/yolo_counts.jsonl
```

If you have a local GPU with 16 GB or more, you can skip Kaggle; the same run is
`python -m countprobe.generate --model flux --design main --seeds 8 --quantize nf4 --out results/study`
followed by
`python -m countprobe.judges --manifest results/study/manifest_flux.jsonl --out results/study/yolo_flux.jsonl`;
the phrasing arm uses `--design phrasing`.

**How exact is the reproduction?** The analyses in 5.1 reproduce every reported number
exactly. Regenerated images use the same prompts and seeds; SD1.5 and SDXL should match
with the pinned versions. FLUX.1-schnell may differ slightly, because the Kaggle
notebook installed unpinned package versions and runs in 4-bit.

### 5.3 Human labelling workflow

```bash
# blind sheets: image id and category only, never the requested count
python scripts/make_blind_sheets.py --sample results/labels/sample.csv \
    --images results/study/images --out results/labels/sheets

# join raw hand counts back to the sample map
python -m scripts.assemble_labels --raw results/labels/raw_H.csv \
    --sample results/labels/sample.csv --annotator H --out results/labels/labels_human.csv
python -m scripts.assemble_labels --raw results/labels/raw_flux.csv \
    --sample results/labels/sample_flux.csv --annotator H --out results/labels/labels_flux.csv
# second annotator (H2), same blind sheets
python -m scripts.assemble_labels --raw results/labels/raw_H2_sd.csv \
    --sample results/labels/sample.csv --out results/labels/labels_human2.csv
python -m scripts.assemble_labels --raw results/labels/raw_H2_flux.csv \
    --sample results/labels/sample_flux.csv --out results/labels/labels_flux2.csv
```

The labelling sheet (`python -m countprobe.label_tool --sample <sample>.csv --out sheet.html`)
copies images to opaque aliases, so it never shows the requested count, model, prompt
or seed.

---

## Where each result is

| Result | Files | Report section |
|---|---|---|
| Response curve, ICC, reachability, success@k | `results/study/reliability/` | 5.1–5.3 |
| Counter audit, 400 SD labels | `results/study/audit/` | 4 |
| Counter audit, 100 FLUX labels | `results/study/audit_flux/` | 4.1 |
| Three-model comparison, variance split | `results/study/flux/` | 5.4 |
| Prompt rewording and retry decision table | `results/study/interventions/` | 6, 7 |
| Threshold sensitivity | `results/study/threshold_sensitivity.json` | Appendix A |
| Report figures | `docs/figures/` | throughout |
| Final talk slides | `assets/Group22_Prompt_or_Dice_Roll.pptx` | – |

The project history is in `docs/process/`: the proposal (`proposal.md`, slides
`assets/proposal.pptx`), literature review, feasibility memo, the TA's
mid-term feedback and how it was answered (`ta_feedback.md`), and every deviation from
the proposal (`deviations.md`).

---

## Limitations

- **Two human counts per image, no adjudication.** A second annotator recounted all 500
  audit images independently (quadratic-weighted kappa 0.95, above the proposal's 0.6);
  the counts differ more often at large N (72% exact on SD at N = 10), and every audit
  number uses the first count. The labels cover the main arm only.
- **RQ4 is limited:** SD1.5 (phrasing, scene, layout) and FLUX.1-schnell (phrasing
  only), N = 4 and 8 only, YOLO counts only; all 33 contrasts are exploratory, with no
  multiplicity correction. SDXL has no intervention arms.
- **SDXL covers the main arm only and FLUX.1-schnell the main and phrasing arms,** at
  8 seeds. FLUX.1-schnell ran in
  4-bit NF4 and was added after the final talk at the TA's suggestion.
- **The response-curve result depends on the counter:** it holds at confidence 0.25 and
  0.5 but not at 0.15, and partly rests on a few umbrella images.
- **Numbers are within-study contrasts** and are not comparable to published counting
  benchmarks, which use different samplers and prompts.

The full list is in report Section 8 and `docs/process/deviations.md`.

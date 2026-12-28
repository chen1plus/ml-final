#!/usr/bin/env bash
# End-to-end study: generate -> judge -> analyse. Restartable at every step.
#
#   bash scripts/run_study.sh              # full study (~4 h on one RTX 4060 laptop)
#   SKIP_GEN=1 bash scripts/run_study.sh   # re-run only judging + analysis
#
# Coverage, and why it is not identical for the two models (8 GB of VRAM):
#   sd15  512 px, 24 steps, all four arms     -> 2,240 images, k = 16 on the main arm
#   sdxl  768 px, 24 steps, main arm only     ->   560 images, k = 8
# SDXL is a cross-model check on the response curve, not a replication of every arm.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh

RUN=${RUN:-results/study}
SDXL_SEEDS=${SDXL_SEEDS:-8}

if [ -z "${SKIP_GEN:-}" ]; then
  "$PY" scripts/download_models.py
  "$PY" -m countprobe.generate --model sd15 --design all \
      --size 512 --steps 24 --out "$RUN"
  "$PY" -m countprobe.generate --model sdxl --design main --seeds "$SDXL_SEEDS" \
      --size 768 --steps 24 --out "$RUN"
fi

# One detector pass per model, at CPU to leave the GPU free for the other model.
"$PY" -m countprobe.judges --manifest "$RUN/manifest_sd15.jsonl" \
    --out "$RUN/yolo_sd15.jsonl" --weights yolo11x.pt --device cpu
"$PY" -m countprobe.judges --manifest "$RUN/manifest_sdxl.jsonl" \
    --out "$RUN/yolo_sdxl.jsonl" --weights yolo11x.pt --device cpu
# FLUX.1-schnell (main arm, k = 8) is generated and judged on Kaggle
# (notebooks/kaggle_flux.ipynb); its counts join the pool when present.
FLUX_COUNTS=()
[ -f "$RUN/yolo_flux.jsonl" ] && FLUX_COUNTS=("$RUN/yolo_flux.jsonl")
cat "$RUN/yolo_sd15.jsonl" "$RUN/yolo_sdxl.jsonl" "${FLUX_COUNTS[@]}" > "$RUN/yolo_counts.jsonl"

LABELS=${LABELS:-results/labels/labels_human.csv}
if [ -f "$LABELS" ]; then
  "$PY" -m countprobe.analyze_reliability --run "$RUN" --conf 0.25 --labels "$LABELS"
  "$PY" -m countprobe.audit --labels "$LABELS" --judge "$RUN/yolo_counts.jsonl" \
      --conf 0.25 --out "$RUN/audit"
else
  echo "no $LABELS yet: skipping the human overlay and the detector audit"
  "$PY" -m countprobe.analyze_reliability --run "$RUN" --conf 0.25
fi
"$PY" -m countprobe.analyze_interventions --run "$RUN" --conf 0.25

echo "done -> $RUN (reliability/, interventions/, audit/)"

#!/usr/bin/env bash
# Wait for the model's main arm, then prepare the 200-image audit sample and its
# blind sheets. Runs unattended while the generator keeps producing other arms.
#
#   bash scripts/prepare_labels.sh                 # SD1.5, waits for 1,120 images
#   MODEL=sdxl bash scripts/prepare_labels.sh      # SDXL, waits for 560 images
#
# The sample is main-only (numeral phrasing, plain scene, no layout) and 200 images
# per model (28-29 per requested count); `make_label_sample --append` keeps the
# other model's rows and renumbers image_id across the combined sample.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh

RUN=${RUN:-results/study}
MODEL=${MODEL:-sd15}
TOTAL=${TOTAL:-200}

case "$MODEL" in
  sd15) DEFAULT_WANT=1120 ;;  # main arm: 10 categories x 7 counts x 16 seeds
  sdxl) DEFAULT_WANT=560 ;;   # main arm: 10 categories x 7 counts x 8 seeds
  *) echo "unknown MODEL=$MODEL (expected sd15 or sdxl)" >&2; exit 2 ;;
esac
WANT=${WANT:-$DEFAULT_WANT}

echo "waiting for $WANT images in $RUN/images/$MODEL ..."
while [ "$(ls "$RUN/images/$MODEL" 2>/dev/null | wc -l)" -lt "$WANT" ]; do
  sleep 30
done
echo "main arm ready at $(date +%H:%M)"

"$PY" -m countprobe.judges --manifest "$RUN/manifest_${MODEL}.jsonl" \
    --out "$RUN/yolo_${MODEL}.jsonl" --weights yolo11x.pt --device cpu \
    --confs 0.15,0.25,0.5

# Main-only stratified sample: 200 images for this model, 28-29 per N.
"$PY" -m scripts.make_label_sample --model "$MODEL" --total "$TOTAL" --append
"$PY" -m scripts.make_label_sheets --sample results/labels/sample.csv \
    --out results/labels/sheets --per-sheet 9 --thumb 512
# Blind HTML sheet: opaque image ids (and categories) only.
"$PY" -m countprobe.label_tool --sample results/labels/sample.csv \
    --out results/labels/sheet.html

echo "READY: results/labels/sheet.html + results/labels/sheets ($(ls results/labels/sheets | wc -l) sheets)"

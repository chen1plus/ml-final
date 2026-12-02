#!/usr/bin/env bash
# Wait for the SD1.5 main arm, then prepare the 200-image audit sample and its sheets.
# Runs unattended while the generator keeps producing the intervention arms.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh

RUN=${RUN:-results/study}
WANT=${WANT:-1120}
MODEL=${MODEL:-sd15}
TOTAL=${TOTAL:-200}

echo "waiting for $WANT images in $RUN/images/$MODEL ..."
while [ "$(ls "$RUN/images/$MODEL" 2>/dev/null | wc -l)" -lt "$WANT" ]; do
  sleep 30
done
echo "main arm ready at $(date +%H:%M)"

"$PY" -m countprobe.judges --manifest "$RUN/manifest_${MODEL}.jsonl" \
    --out "$RUN/yolo_${MODEL}.jsonl" --weights yolo11x.pt --device cpu --conf 0.15,0.25,0.5

"$PY" -m scripts.make_label_sample --model "$MODEL" --total "$TOTAL" --append
"$PY" -m scripts.make_label_sheets --sample results/labels/sample.csv \
    --out results/labels/sheets --per-sheet 9 --thumb 512

echo "READY: results/labels/sheets ($(ls results/labels/sheets | wc -l) sheets)"

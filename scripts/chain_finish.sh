#!/usr/bin/env bash
# Finish the study unattended after the SD1.5 bank is complete:
#   judge SD1.5 -> generate the SDXL main arm -> judge SDXL -> run every analysis.
# Safe to re-run: generation and judging skip nothing, but each step is deterministic.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh

RUN=${RUN:-results/study}
SD15_TOTAL=${SD15_TOTAL:-2240}
SDXL_SEEDS=${SDXL_SEEDS:-8}
LABELS=${LABELS:-results/labels/labels_human.csv}

echo "waiting for $SD15_TOTAL SD1.5 images ..."
while [ "$(ls "$RUN/images/sd15" 2>/dev/null | wc -l)" -lt "$SD15_TOTAL" ]; do
  sleep 30
done
echo "SD1.5 bank complete at $(date +%H:%M)"

"$PY" -m countprobe.judges --manifest "$RUN/manifest_sd15.jsonl" \
    --out "$RUN/yolo_sd15.jsonl" --weights yolo11x.pt --device cpu --batch 16
echo "SD1.5 judged at $(date +%H:%M)"

"$PY" -m countprobe.generate --model sdxl --design main --seeds "$SDXL_SEEDS" \
    --size 768 --steps 24 --out "$RUN"
"$PY" -m countprobe.judges --manifest "$RUN/manifest_sdxl.jsonl" \
    --out "$RUN/yolo_sdxl.jsonl" --weights yolo11x.pt --device cpu --batch 16
cat "$RUN/yolo_sd15.jsonl" "$RUN/yolo_sdxl.jsonl" > "$RUN/yolo_counts.jsonl"
echo "SDXL judged at $(date +%H:%M)"

if [ -f "$LABELS" ]; then
  "$PY" -m countprobe.analyze_reliability --run "$RUN" --conf 0.25 --labels "$LABELS"
else
  "$PY" -m countprobe.analyze_reliability --run "$RUN" --conf 0.25
fi
"$PY" -m countprobe.analyze_interventions --run "$RUN" --conf 0.25
echo "ANALYSES DONE at $(date +%H:%M)"

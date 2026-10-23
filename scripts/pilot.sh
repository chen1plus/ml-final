#!/usr/bin/env bash
# Diagnostic pilot: 3 prompts x 16 seeds. Answers "is there a signal to measure?"
# Works on macOS (MPS) and Linux (CUDA).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-sd15}
OUT=${OUT:-results/pilot_diag}
SIZE=${SIZE:-512}

mkdir -p "$OUT"
for spec in "4 apple" "8 cup" "10 dog"; do
  set -- $spec
  "$PY" -m countprobe.generate \
    --model "$MODEL" --size "$SIZE" --steps 24 --low-vram \
    --counts "$1" --categories "$2" --phrasings numeral --seeds 16 \
    --out "$OUT"
done

"$PY" -m countprobe.judges \
  --manifest "$OUT/manifest.jsonl" \
  --out "$OUT/yolo_counts.jsonl" \
  --weights yolo11s.pt --device auto

"$PY" -m countprobe.analyze_reliability --run "$OUT" --conf 0.25

echo "done -> $OUT (response_curve.png, reachability.png, success_at_k.png, reliability.json)"

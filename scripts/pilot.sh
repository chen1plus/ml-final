#!/usr/bin/env bash
# Pilot run: ~150 images, then judge + analysis. Works on macOS (MPS) and Linux/Windows-WSL (CUDA).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
MODEL=${MODEL:-sd15}
OUT=${OUT:-results/pilot}

"$PY" -m countprobe.generate \
  --model "$MODEL" \
  --size 512 --steps 24 --low-vram \
  --counts 2,3,4,5,6,8 \
  --categories apple,cup,chair,dog,book,umbrella \
  --phrasings numeral --scenes plain \
  --seeds 4 --out "$OUT"

"$PY" -m countprobe.judges \
  --manifest "$OUT/manifest.jsonl" \
  --out "$OUT/yolo_counts.jsonl" \
  --weights yolo11s.pt --device auto

"$PY" -m countprobe.analyze --run "$OUT" --conf 0.25

echo "done -> $OUT (see accuracy_vs_n.png, count_distribution.png, summary.csv)"

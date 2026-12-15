#!/usr/bin/env bash
# Diagnostic smoke test of the current pipeline, not the study:
#   generate -> judges -> analyze_reliability on a few main-arm prompts.
#
#   bash scripts/pilot.sh
#   MODEL=sd15 LIMIT=14 SEEDS=2 OUT=results/pilot_diag bash scripts/pilot.sh
#
# `--design main` picks the main grid (10 categories x 7 counts); `--limit 14`
# gives the first 14 prompts (all n=2 plus four n=3) and `--seeds 2` gives two
# seeds per prompt, enough for the analysis CLI to exercise every output. This
# is a quick wiring check, not a signal measurement; use scripts/run_study.sh
# for the full design.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_env.sh

MODEL=${MODEL:-sd15}
OUT=${OUT:-results/pilot_diag}
LIMIT=${LIMIT:-14}
SEEDS=${SEEDS:-2}

mkdir -p "$OUT"

"$PY" -m countprobe.generate --model "$MODEL" --design main \
    --limit "$LIMIT" --seeds "$SEEDS" --out "$OUT"

"$PY" -m countprobe.judges \
    --manifest "$OUT/manifest_${MODEL}.jsonl" \
    --out "$OUT/yolo_${MODEL}.jsonl" \
    --weights yolo11x.pt --device auto --confs 0.15,0.25,0.5

# analyze_reliability reads the combined yolo_counts.jsonl.
cp "$OUT/yolo_${MODEL}.jsonl" "$OUT/yolo_counts.jsonl"

"$PY" -m countprobe.analyze_reliability --run "$OUT" --conf 0.25

echo "done -> $OUT (reliability/*.png, reliability.json; diagnostic smoke test only)"

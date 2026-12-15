# Diagnostic smoke test of the current pipeline on Windows (PowerShell):
# generate -> judges -> analyze_reliability on a few main-arm prompts.
#
# One-time setup:
#   py -3.11 -m venv .venv
#   .venv\Scripts\python.exe -m pip install -r requirements.txt
# Then run:
#   .\scripts\pilot.ps1
# Overrides via environment variables: MODEL, OUT, LIMIT, SEEDS.
# This is a wiring check only; use scripts/run_study.sh for the full study.

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$PY = ".\.venv\Scripts\python.exe"
$MODEL = if ($env:MODEL) { $env:MODEL } else { "sd15" }
$OUT = if ($env:OUT) { $env:OUT } else { "results\pilot_diag" }
$LIMIT = if ($env:LIMIT) { $env:LIMIT } else { "14" }
$SEEDS = if ($env:SEEDS) { $env:SEEDS } else { "2" }

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

& $PY -m countprobe.generate --model $MODEL --design main --limit $LIMIT --seeds $SEEDS --out $OUT
if ($LASTEXITCODE -ne 0) { throw "countprobe.generate failed" }

& $PY -m countprobe.judges --manifest "$OUT\manifest_$MODEL.jsonl" --out "$OUT\yolo_$MODEL.jsonl" --weights yolo11x.pt --device auto --confs "0.15,0.25,0.5"
if ($LASTEXITCODE -ne 0) { throw "countprobe.judges failed" }

# analyze_reliability reads the combined yolo_counts.jsonl.
Copy-Item "$OUT\yolo_$MODEL.jsonl" "$OUT\yolo_counts.jsonl" -Force

& $PY -m countprobe.analyze_reliability --run $OUT --conf 0.25
if ($LASTEXITCODE -ne 0) { throw "countprobe.analyze_reliability failed" }

Write-Host "done -> $OUT (reliability/*.png, reliability.json; diagnostic smoke test only)"

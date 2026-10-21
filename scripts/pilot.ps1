# Pilot on the RTX 5060 (Windows, PowerShell)
# One-time setup:
#   py -3.11 -m venv .venv
#   .venv\Scripts\pip install -r requirements.txt
# Then run:
#   .\scripts\pilot.ps1

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$PY = ".\.venv\Scripts\python.exe"
$MODEL = if ($env:MODEL) { $env:MODEL } else { "sd15" }
$OUT = if ($env:OUT) { $env:OUT } else { "results\pilot" }

& $PY -m countprobe.generate --model $MODEL --size 512 --steps 24 --low-vram `
  --counts 2,3,4,5,6,8 `
  --categories apple,cup,chair,dog,book,umbrella `
  --phrasings numeral --scenes plain `
  --seeds 4 --out $OUT

& $PY -m countprobe.judges --manifest "$OUT\manifest.jsonl" `
  --out "$OUT\yolo_counts.jsonl" --weights yolo11s.pt --device auto

& $PY -m countprobe.analyze --run $OUT --conf 0.25

Write-Host "done -> $OUT"

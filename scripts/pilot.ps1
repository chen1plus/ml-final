# Diagnostic pilot on the RTX 5060 (Windows, PowerShell): 3 prompts x 16 seeds
# One-time setup:
#   py -3.11 -m venv .venv
#   .venv\Scripts\pip install -r requirements.txt
# Then run:
#   .\scripts\pilot.ps1

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$PY = ".\.venv\Scripts\python.exe"
$MODEL = if ($env:MODEL) { $env:MODEL } else { "sd15" }
$OUT = if ($env:OUT) { $env:OUT } else { "results\pilot_diag" }
$SIZE = if ($env:SIZE) { $env:SIZE } else { "512" }

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

$runs = @(
  @{ n = "4";  c = "apple" },
  @{ n = "8";  c = "cup" },
  @{ n = "10"; c = "dog" }
)

foreach ($r in $runs) {
  & $PY -m countprobe.generate --model $MODEL --size $SIZE --steps 24 --low-vram `
    --counts $r.n --categories $r.c --phrasings numeral --seeds 16 --out $OUT
}

& $PY -m countprobe.judges --manifest "$OUT\manifest.jsonl" `
  --out "$OUT\yolo_counts.jsonl" --weights yolo11s.pt --device auto

& $PY -m countprobe.analyze_reliability --run $OUT --conf 0.25

Write-Host "done -> $OUT"

[CmdletBinding()]
param(
    [string]$Manifest = "corpus\manifest.json",
    [string]$Case = "grabacion-8",
    [int]$Bitrate = 12000,
    [int]$Warmup = 3,
    [int]$Repeats = 20,
    [string]$Output = "benchmarks\opus-performance.json"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"
$python = Join-Path (Split-Path $root -Parent) "voice-manifold-explorer\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = "python" }
@"
import json
from pathlib import Path
from largesc_mimi_lab.audio import read_audio
from largesc_mimi_lab.benchmark import opus_performance
from largesc_mimi_lab.corpus import load_manifest
root = Path(r'''$root''')
case = next(c for c in load_manifest(root / r'''$Manifest''') if c.slug == r'''$Case''')
samples, _ = read_audio(Path(case.path).read_bytes(), Path(case.path).name)
result = opus_performance(samples, bitrate_bps=$Bitrate, warmup=$Warmup, repeats=$Repeats)
out = root / r'''$Output'''; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2), encoding="utf-8"); print(out)
"@ | & $python -

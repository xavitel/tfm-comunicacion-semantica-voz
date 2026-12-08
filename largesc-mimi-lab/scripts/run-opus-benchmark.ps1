[CmdletBinding()]
param(
    [string]$Manifest = "corpus\manifest.json",
    [string]$Case = "grabacion-8",
    [int]$Bitrate = 12000,
    [double]$LossRate = 0,
    [int]$BurstLength = 1,
    [int]$Seed = 42,
    [string]$Output = "benchmarks"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"
$python = Join-Path (Split-Path $root -Parent) "voice-manifold-explorer\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = "python" }
@"
import json
from pathlib import Path
from largesc_mimi_lab.benchmark import run_opus_benchmark, save_experiment
from largesc_mimi_lab.types import ChannelConfig
root = Path(r'''$root''')
result = run_opus_benchmark(root / r'''$Manifest''', root / r'''$Output''', case_slug=r'''$Case''', bitrate_bps=$Bitrate, channel=ChannelConfig($LossRate, $BurstLength, $Seed, "native"))
save_experiment(result, Path(result.artifacts_dir) / "experiment.json")
print(f"Experiment written: {result.artifacts_dir}")
"@ | & $python -

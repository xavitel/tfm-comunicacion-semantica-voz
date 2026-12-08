[CmdletBinding()]
param(
    [string]$DataDir = "..\voice-manifold-explorer\data",
    [string]$Output = "corpus\manifest.json"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $root "src"
$python = Join-Path (Split-Path $root -Parent) "voice-manifold-explorer\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { $python = "python" }
@"
from pathlib import Path
from largesc_mimi_lab.corpus import build_voiceexp_manifest, write_manifest
root = Path(r'''$root''')
data = (root / r'''$DataDir''').resolve()
out = (root / r'''$Output''').resolve()
write_manifest(build_voiceexp_manifest(data), out)
print(f"Manifest written: {out}")
"@ | & $python -

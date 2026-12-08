[CmdletBinding()]
param(
    [string]$Manifest = "$PSScriptRoot\..\corpus\reuse-pilot-manifest.json"
)

$ErrorActionPreference = "Stop"
$payload = Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json
$root = Split-Path -Parent (Split-Path -Parent $Manifest)
foreach ($case in $payload.cases) {
    $source = [string]$case.source_audio
    $target = Join-Path $root ([string]$case.remote_audio)
    if (-not (Test-Path -LiteralPath $source)) { throw "Falta audio de origen: $source" }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
    Copy-Item -LiteralPath $source -Destination $target -Force
    Write-Host "Staged $target"
}

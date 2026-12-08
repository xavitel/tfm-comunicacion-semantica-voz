[CmdletBinding()]
param(
    [string]$Region = "eu-south-2",
    [string]$InstanceId = "i-0d42b6d90be4caf04",
    [string]$Bucket = "largesc-lab-154281998833-20260812"
)

$ErrorActionPreference = "Stop"
$scriptRoot = Split-Path -Parent $PSScriptRoot
$staging = Join-Path $env:TEMP "largesc-mimi-lab-publish"
$zip = Join-Path $env:TEMP "largesc-mimi-lab.zip"
Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $staging | Out-Null
Copy-Item -LiteralPath (Join-Path $scriptRoot 'app.py') -Destination $staging
Copy-Item -LiteralPath (Join-Path $scriptRoot 'src') -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $scriptRoot 'requirements-web.txt') -Destination $staging
$meanvc2Config = Join-Path $scriptRoot 'config\meanvc2-artifacts.json'
if (Test-Path -LiteralPath $meanvc2Config) {
    New-Item -ItemType Directory -Path (Join-Path $staging 'config') -Force | Out-Null
    Copy-Item -LiteralPath $meanvc2Config -Destination (Join-Path $staging 'config')
}
$voiceexpLibrary = Join-Path (Split-Path $scriptRoot -Parent) 'voice-manifold-explorer\data'
if (Test-Path -LiteralPath $voiceexpLibrary) {
    Copy-Item -LiteralPath $voiceexpLibrary -Destination (Join-Path $staging 'library') -Recurse
}
$transcripts = Join-Path (Split-Path (Split-Path $scriptRoot -Parent) -Parent) 'LargeSC-spanish-comparison\20260812T160120Z\transcripts\transcriptions.json'
if (Test-Path -LiteralPath $transcripts) { Copy-Item -LiteralPath $transcripts -Destination (Join-Path $staging 'transcriptions.json') }
Compress-Archive -Path (Join-Path $staging '*') -DestinationPath $zip -Force
$encoded = [Convert]::ToBase64String([IO.File]::ReadAllBytes($zip))
$objectKey = "inputs/spanish/web-staging/largesc-mimi-lab-$([Guid]::NewGuid().ToString('N')).zip"
aws s3 cp $zip "s3://$Bucket/$objectKey" --region $Region | Out-Null

$command = @"
set -e
mkdir -p /opt/largesc-web/app /opt/largesc-web/site-packages /opt/largesc-web/prepared /opt/largesc-web/library /opt/largesc-web/runs /opt/largesc-web/saved-tests
aws s3 cp 's3://$Bucket/$objectKey' /tmp/largesc-mimi-lab.zip
rm -rf /opt/largesc-web/app/*
python3 - <<'PY'
import pathlib
import shutil
import zipfile
target = pathlib.Path('/opt/largesc-web/app')
with zipfile.ZipFile('/tmp/largesc-mimi-lab.zip') as archive:
    for member in archive.infolist():
        name = member.filename.replace('\\', '/')
        destination = target / name
        if member.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open('wb') as output:
                shutil.copyfileobj(source, output)
PY
if [ -d /opt/largesc-web/app/library ]; then cp -f /opt/largesc-web/app/library/* /opt/largesc-web/library/; fi
if ! /opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python -c 'import streamlit' >/dev/null 2>&1; then
  pip3 install --target /opt/largesc-web/site-packages -r /opt/largesc-web/app/requirements-web.txt
fi
# Seed-VC stays in its own checkout/venv because its archived requirements pin
# an older Transformers/NumPy stack than the MIMI/RE-USE web application.
if [ ! -f /opt/largesc-web/models/seed-vc/inference_v2.py ]; then
  mkdir -p /opt/largesc-web/models
  rm -rf /opt/largesc-web/models/seed-vc
  git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /opt/largesc-web/models/seed-vc
fi
seedvc_python=/opt/semantic-voice-communication/experiments/network_robustness/largesc/.venv/bin/python
if ! `$seedvc_python -m pip --version >/dev/null 2>&1; then
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/seed-vc-get-pip.py
  `$seedvc_python /tmp/seed-vc-get-pip.py
fi
if [ ! -f /opt/largesc-web/seed-vc-site/.installed ]; then
  rm -rf /opt/largesc-web/seed-vc-site
  mkdir -p /opt/largesc-web/seed-vc-site
  `$seedvc_python - <<'PY'
from pathlib import Path
source = Path('/opt/largesc-web/models/seed-vc/requirements.txt').read_text(encoding='utf-8').splitlines()
skip = ('torch', 'torchvision', 'torchaudio', 'FreeSimpleGUI', 'sounddevice', 'numpy', 'scipy')
selected = [line for line in source if line.strip() and not line.lstrip().startswith(skip)]
Path('/opt/largesc-web/seed-vc-requirements.txt').write_text('\n'.join(selected) + '\n', encoding='utf-8')
PY
  `$seedvc_python -m pip install --no-cache-dir --target /opt/largesc-web/seed-vc-site --no-deps -r /opt/largesc-web/seed-vc-requirements.txt
  `$seedvc_python -m pip install --no-cache-dir --target /opt/largesc-web/seed-vc-site --no-deps descript-audio-codec omegaconf antlr4-python3-runtime==4.9.3 lazy_loader soxr decorator pooch numba llvmlite msgpack matplotlib pillow pyparsing fonttools cycler kiwisolver python-dateutil six audioread resampy
  `$seedvc_python -m pip install --no-cache-dir --target /opt/largesc-web/seed-vc-site --no-deps tokenizers==0.20.3 huggingface-hub==0.28.1
  touch /opt/largesc-web/seed-vc-site/.installed
fi
mkdir -p /opt/largesc-web/models/seed-vc-cache
git -C /opt/largesc-web/models/seed-vc rev-parse HEAD > /opt/largesc-web/models/seed-vc-cache/commit.txt || true
mkdir -p /opt/largesc-web/prepared/jorge1 /opt/largesc-web/prepared/luis1 /opt/largesc-web/prepared/sara1 /opt/largesc-web/prepared/javier-prueba
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/data/spanish-wav/jorge1.wav /opt/largesc-web/prepared/jorge1/input.wav
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/data/spanish-wav/luis1.wav /opt/largesc-web/prepared/luis1/input.wav
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/data/spanish-wav/sara1.wav /opt/largesc-web/prepared/sara1/input.wav
javier_source=`$(find /opt/semantic-voice-communication/experiments/network_robustness/largesc/data/spanish-wav -maxdepth 1 -type f -name '*2*.wav' | head -n 1)
test -n "`$javier_source"
cp "`$javier_source" /opt/largesc-web/prepared/javier-prueba/input.wav
if [ -f /opt/largesc-web/app/transcriptions.json ]; then cp /opt/largesc-web/app/transcriptions.json /opt/largesc-web/prepared/transcriptions.json; fi
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/results/spanish-mimi/jorge1_mimi.wav /opt/largesc-web/prepared/jorge1/mimi.wav
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/results/spanish-mimi/luis1_mimi.wav /opt/largesc-web/prepared/luis1/mimi.wav
cp /opt/semantic-voice-communication/experiments/network_robustness/largesc/results/spanish-mimi/sara1_mimi.wav /opt/largesc-web/prepared/sara1/mimi.wav
javier_mimi=`$(find /opt/semantic-voice-communication/experiments/network_robustness/largesc/results/spanish-mimi -maxdepth 1 -type f -name '*2*_mimi.wav' | head -n 1)
test -n "`$javier_mimi"
cp "`$javier_mimi" /opt/largesc-web/prepared/javier-prueba/mimi.wav
"@
$parameters = @{ commands = @($command) } | ConvertTo-Json -Compress
$parametersFile = Join-Path $env:TEMP "largesc-mimi-parameters.json"
[System.IO.File]::WriteAllText($parametersFile, $parameters, [System.Text.UTF8Encoding]::new($false))
$id = aws ssm send-command --region $Region --instance-ids $InstanceId --document-name AWS-RunShellScript --parameters "file://$parametersFile" --query Command.CommandId --output text
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($id)) { throw "AWS SSM no aceptó el comando de publicación." }
Write-Host "Publicado mediante SSM: $id"
Write-Host "Valida con: aws ssm get-command-invocation --region $Region --command-id $id --instance-id $InstanceId"
Write-Host "Staging privado: s3://$Bucket/$objectKey (elimínalo tras validar la publicación)."

[CmdletBinding()]
param(
    [string]$Region = "eu-south-2",
    [string]$InstanceId = "i-0d42b6d90be4caf04",
    [string]$Bucket = "largesc-lab-154281998833-20260812"
)

$ErrorActionPreference = "Stop"
$scriptRoot = Split-Path -Parent $PSScriptRoot
$staging = Join-Path $env:TEMP "largesc-reuse-pilot-publish"
$zip = Join-Path $env:TEMP "largesc-reuse-pilot.zip"
Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path (Join-Path $staging "corpus\reuse-pilot\source") -Force | Out-Null
New-Item -ItemType Directory -Path (Join-Path $staging "scripts") -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $scriptRoot "corpus\reuse-pilot-manifest.json") -Destination (Join-Path $staging "corpus")
Get-ChildItem -LiteralPath (Join-Path $scriptRoot "corpus\reuse-pilot\source") -File | Copy-Item -Destination (Join-Path $staging "corpus\reuse-pilot\source") -Force
Copy-Item -LiteralPath (Join-Path $scriptRoot "src") -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $scriptRoot "scripts\run_reuse_pilot.py") -Destination (Join-Path $staging "scripts")
Compress-Archive -Path (Join-Path $staging '*') -DestinationPath $zip -Force
$objectKey = "inputs/spanish/web-staging/reuse-pilot-$([Guid]::NewGuid().ToString('N')).zip"
aws s3 cp $zip "s3://$Bucket/$objectKey" --region $Region
$command = @"
set -e
TARGET=/opt/largesc-web/reuse-pilot
rm -rf "`$TARGET"
mkdir -p "`$TARGET"
aws s3 cp 's3://$Bucket/$objectKey' /tmp/reuse-pilot.zip --region $Region
python3 - <<'PY'
import pathlib, shutil, zipfile
target = pathlib.Path('/opt/largesc-web/reuse-pilot')
with zipfile.ZipFile('/tmp/reuse-pilot.zip') as archive:
    for member in archive.infolist():
        name = member.filename.replace(chr(92), '/')
        dest = target / name
        if member.is_dir() or member.filename.endswith(('\\', '/')): dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, dest.open('wb') as dst: shutil.copyfileobj(src, dst)
PY
echo 'reuse-pilot-uploaded'
find "`$TARGET/corpus/reuse-pilot/source" -type f -printf '%f %s bytes\\n' | sort
"@
$parameters = @{ commands = @($command) } | ConvertTo-Json -Compress
$parametersFile = Join-Path $env:TEMP "reuse-pilot-parameters.json"
[IO.File]::WriteAllText($parametersFile, $parameters, [Text.UTF8Encoding]::new($false))
$id = aws ssm send-command --region $Region --instance-ids $InstanceId --document-name AWS-RunShellScript --parameters "file://$parametersFile" --query Command.CommandId --output text
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($id)) { throw "SSM no aceptó la publicación del piloto." }
Write-Host "CommandId=$id"
Write-Host "Object=s3://$Bucket/$objectKey"

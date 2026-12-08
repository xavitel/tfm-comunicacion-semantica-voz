[CmdletBinding()]
param(
    [string]$Region = "eu-south-2",
    [string]$InstanceId = "i-0d42b6d90be4caf04",
    [string]$Bucket = "largesc-lab-154281998833-20260812"
)
$ErrorActionPreference = "Stop"
$scriptRoot = Split-Path -Parent $PSScriptRoot
$staging = Join-Path $env:TEMP "largesc-mimi-lab-code-publish"
$zip = Join-Path $env:TEMP "largesc-mimi-lab-code.zip"
Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $staging | Out-Null
Copy-Item -LiteralPath (Join-Path $scriptRoot 'app.py') -Destination $staging
Copy-Item -LiteralPath (Join-Path $scriptRoot 'src') -Destination $staging -Recurse
Copy-Item -LiteralPath (Join-Path $scriptRoot 'requirements-web.txt') -Destination $staging
Compress-Archive -Path (Join-Path $staging '*') -DestinationPath $zip -Force
$objectKey = "inputs/spanish/web-staging/largesc-mimi-lab-code-$([Guid]::NewGuid().ToString('N')).zip"
aws s3 cp $zip "s3://$Bucket/$objectKey" --region $Region | Out-Null
$command = @"
set -e
mkdir -p /opt/largesc-web/app /opt/largesc-web/site-packages
aws s3 cp 's3://$Bucket/$objectKey' /tmp/largesc-mimi-lab-code.zip
rm -rf /opt/largesc-web/app/*
python3 - <<'PY'
import pathlib, shutil, zipfile
target = pathlib.Path('/opt/largesc-web/app')
with zipfile.ZipFile('/tmp/largesc-mimi-lab-code.zip') as archive:
    for member in archive.infolist():
        destination = target / member.filename.replace('\\', '/')
        if member.is_dir(): destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open('wb') as output: shutil.copyfileobj(source, output)
PY
"@
$parameters = @{ commands = @($command) } | ConvertTo-Json -Compress
$parametersFile = Join-Path $env:TEMP "largesc-mimi-code-only-parameters.json"
[IO.File]::WriteAllText($parametersFile, $parameters, [Text.UTF8Encoding]::new($false))
$id = aws ssm send-command --region $Region --instance-ids $InstanceId --document-name AWS-RunShellScript --parameters "file://$parametersFile" --query Command.CommandId --output text
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($id)) { throw "AWS SSM no aceptó el comando de publicación de código." }
Write-Host "Código publicado mediante SSM: $id"
